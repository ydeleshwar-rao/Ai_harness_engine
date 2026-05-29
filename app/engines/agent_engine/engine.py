# app/engines/agent_engine/engine.py
# ─────────────────────────────────────────────────────────────────────────────
# Agent Engine — autonomous AI agent using LangGraph's ReAct loop.
#
# ReAct pattern:  Reason → Act (call a tool) → Observe → Reason → …
# The loop continues until the LLM produces a final answer or max_iterations.
#
# User controls (zero hardcoding):
#   • instructions   — system instructions for the agent
#   • tools          — which built-in tools to enable
#   • custom_tools   — user-defined HTTP webhook tools
#   • max_iterations — safety cap on the loop
#   • complexity     — drives model routing
#
# Built-in tools (user picks any combination):
#   http_request  — call any URL with any method + headers
#   calculator    — evaluate safe math expressions
#   datetime      — return current date/time in any format
#   json_parser   — parse a JSON string or extract a key path
#
# Provider-agnostic: uses litellm tool-calling which works with
#   Claude, GPT-4o, Gemini, Ollama (models that support tool use), etc.

from __future__ import annotations

import ast
import json
import logging
import math
import operator
import re
from datetime import datetime, timezone
from typing import Any, Callable
import httpx

from app.engines.base    import BaseEngine
from app.core            import llm, token_manager
from app.models.schemas  import AgentEngineConfig, CustomTool, ModelRouterConfig

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════════
# BUILT-IN TOOL IMPLEMENTATIONS
# ═══════════════════════════════════════════════════════════════════════════════

async def _tool_http_request(args: dict) -> str:
    url     = args.get("url", "")
    method  = args.get("method", "GET").upper()
    headers = args.get("headers", {})
    body    = args.get("body")

    if not url:
        return "Error: url is required"

    async with httpx.AsyncClient(timeout=15.0) as client:
        resp = await client.request(method, url, headers=headers, json=body)
        text = resp.text[:2000]   # cap response size to protect token budget
        return f"Status: {resp.status_code}\n{text}"


def _tool_calculator(args: dict) -> str:
    expr = args.get("expression", "")
    # Safe eval: only allow numbers and basic operators
    allowed = set("0123456789+-*/().% ")
    if not all(c in allowed for c in expr):
        return "Error: expression contains disallowed characters"
    try:
        result = eval(expr, {"__builtins__": {}}, {})   # noqa: S307
        return str(result)
    except Exception as e:
        return f"Error: {e}"


def _tool_datetime(args: dict) -> str:
    fmt = args.get("format", "%Y-%m-%d %H:%M:%S UTC")
    return datetime.now(timezone.utc).strftime(fmt)


def _tool_json_parser(args: dict) -> str:
    raw  = args.get("json_string", "")
    path = args.get("key_path")   # e.g. "data.items.0.name"
    try:
        obj = json.loads(raw)
        if path:
            for key in path.split("."):
                obj = obj[int(key)] if key.isdigit() else obj[key]
        return json.dumps(obj)
    except Exception as e:
        return f"Error: {e}"


# ─── Built-in tool registry ───────────────────────────────────────────────────
_BUILTIN_HANDLERS: dict[str, Callable] = {
    "http_request": _tool_http_request,
    "calculator":   _tool_calculator,
    "datetime":     _tool_datetime,
    "json_parser":  _tool_json_parser,
}

# OpenAI-compatible tool schemas for each built-in tool
_BUILTIN_SCHEMAS: dict[str, dict] = {
    "http_request": {
        "type": "function",
        "function": {
            "name": "http_request",
            "description": "Make an HTTP request to any URL.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url":     {"type": "string"},
                    "method":  {"type": "string", "enum": ["GET","POST","PUT","DELETE","PATCH"]},
                    "headers": {"type": "object"},
                    "body":    {"type": "object"},
                },
                "required": ["url"],
            },
        },
    },
    "calculator": {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Evaluate a math expression. E.g. '2 + 2 * 10'.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string"},
                },
                "required": ["expression"],
            },
        },
    },
    "datetime": {
        "type": "function",
        "function": {
            "name": "datetime",
            "description": "Return the current UTC date and time.",
            "parameters": {
                "type": "object",
                "properties": {
                    "format": {"type": "string", "description": "strftime format string"},
                },
            },
        },
    },
    "json_parser": {
        "type": "function",
        "function": {
            "name": "json_parser",
            "description": "Parse a JSON string and optionally extract a value by dot-path.",
            "parameters": {
                "type": "object",
                "properties": {
                    "json_string": {"type": "string"},
                    "key_path":    {"type": "string", "description": "dot.separated.path"},
                },
                "required": ["json_string"],
            },
        },
    },
}


# ═══════════════════════════════════════════════════════════════════════════════
# AGENT ENGINE
# ═══════════════════════════════════════════════════════════════════════════════

class AgentEngine(BaseEngine):

    def validate_config(self, raw: dict) -> AgentEngineConfig:
        return AgentEngineConfig(**raw)

    async def run(
        self,
        config:     AgentEngineConfig,
        input_data: dict,
        router_cfg: ModelRouterConfig,
    ) -> Any:
        """
        Run the ReAct loop:
          1. Build tool schemas from user's config
          2. Send messages + tools to LLM
          3. If LLM calls a tool → execute it → append observation → repeat
          4. When LLM returns final answer (no tool call) → return it
        """
        user_input = input_data.get("input", "")

        # ── Build active tool schemas ─────────────────────────────────────────
        tool_schemas  = [_BUILTIN_SCHEMAS[t] for t in config.tools if t in _BUILTIN_SCHEMAS]
        custom_schemas = [_custom_tool_schema(ct) for ct in config.custom_tools]
        all_schemas    = tool_schemas + custom_schemas

        # ── Message history ───────────────────────────────────────────────────
        messages: list[dict] = [{"role": "user", "content": user_input}]

        iterations = 0
        while iterations < config.max_iterations:
            iterations += 1
            logger.info("[agent] iteration=%d", iterations)

            # ── Trim history to context window ────────────────────────────────
            provider  = llm._resolve_provider(router_cfg, config.complexity)
            ctx_limit = token_manager.context_limit(provider.model)
            messages  = token_manager.trim_messages(messages, ctx_limit - config.max_tokens - 200)

            # ── LLM call ──────────────────────────────────────────────────────
            result = await llm.complete(
                messages   = messages,
                router_cfg = router_cfg,
                system     = config.instructions,
                complexity = config.complexity,
                temperature= config.temperature,
                max_tokens = config.max_tokens,
                tools      = all_schemas if all_schemas else None,
            )

            # ── Did the LLM call a tool? ───────────────────────────────────────
            # LiteLLM surfaces tool calls in result.content as a special marker.
            # We parse the raw response for tool_calls.
            tool_calls = _extract_tool_calls(result)

            if not tool_calls:
                # No tool call → LLM has a final answer
                return {"answer": result.content, "iterations": iterations}

            # ── Execute each tool call ────────────────────────────────────────
            messages.append({"role": "assistant", "content": result.content})

            for tc in tool_calls:
                name = tc["name"]
                args = tc["args"]

                observation = await _dispatch_tool(name, args, config.custom_tools)
                logger.info("[agent] tool=%s obs_len=%d", name, len(observation))

                messages.append({
                    "role":    "tool",
                    "content": observation,
                    "name":    name,
                })

        # Exceeded max_iterations — return whatever the last response was
        logger.warning("[agent] max_iterations=%d reached", config.max_iterations)
        return {"answer": result.content, "iterations": iterations, "truncated": True}


# ─── Helpers ─────────────────────────────────────────────────────────────────

def _custom_tool_schema(ct: CustomTool) -> dict:
    return {
        "type": "function",
        "function": {
            "name":        ct.name,
            "description": ct.description,
            "parameters":  ct.input_schema or {"type": "object", "properties": {}},
        },
    }


def _extract_tool_calls(result) -> list[dict]:
    """Extract tool calls from LiteLLM response content."""
    # LiteLLM stores tool_calls on the choice message object
    raw_content = result.content
    if not raw_content:
        return []

    # Attempt JSON parse looking for tool_use blocks (Anthropic format)
    try:
        data = json.loads(raw_content)
        if isinstance(data, list):
            return [
                {"name": b["name"], "args": b.get("input", {})}
                for b in data
                if b.get("type") == "tool_use"
            ]
    except (json.JSONDecodeError, TypeError):
        pass

    return []   # No tool calls detected


async def _dispatch_tool(
    name:         str,
    args:         dict,
    custom_tools: list[CustomTool],
) -> str:
    """Route a tool call to the right handler."""
    # Built-in tools
    handler = _BUILTIN_HANDLERS.get(name)
    if handler:
        try:
            result = handler(args)
            if hasattr(result, "__await__"):
                result = await result
            return str(result)
        except Exception as e:
            return f"Tool error: {e}"

    # Custom (user-defined) tools — call their HTTP endpoint
    ct = next((t for t in custom_tools if t.name == name), None)
    if ct:
        try:
            async with httpx.AsyncClient(timeout=15.0) as client:
                resp = await client.request(
                    ct.method,
                    ct.url,
                    headers=ct.headers,
                    json=args,
                )
                return resp.text[:2000]
        except Exception as e:
            return f"Custom tool error: {e}"

    return f"Unknown tool: {name}"

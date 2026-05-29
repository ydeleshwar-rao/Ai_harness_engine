# app/core/llm.py
# ─────────────────────────────────────────────────────────────────────────────
# Universal LLM adapter via LiteLLM.
#
# Supports ANY provider — cloud or local — with zero code changes:
#   cloud  → "claude-sonnet-4-6"  / "gpt-4o" / "gemini/gemini-pro"
#   local  → "ollama/llama3.2"    / "ollama/mistral" / "ollama/phi4"
#   custom → model="openai/x", api_base="http://my-server:8080/v1"
#
# Cost optimisation baked in:
#   1. Anthropic prompt-prefix caching   (90 % discount on system prompts)
#   2. Complexity-driven model routing   (route cheap tasks to cheap models)
#   3. Per-call usage tracking           (tokens + estimated USD)

from __future__ import annotations

import os
import time
import logging
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Optional

import litellm
from litellm import acompletion, token_counter

from app.models.schemas import ModelRouterConfig, ProviderConfig

logger = logging.getLogger(__name__)

# Silence litellm's verbose output in production
litellm.set_verbose = os.getenv("LITELLM_DEBUG", "false").lower() == "true"


# ─── Cost table (USD per 1 K tokens) ─────────────────────────────────────────
# Used as fallback when LiteLLM can't fetch live pricing.
# Local/Ollama models are FREE — cost = 0.
_COST_TABLE: dict[str, dict[str, float]] = {
    "claude-sonnet-4-6":          {"input": 0.003,    "output": 0.015},
    "claude-opus-4-7":            {"input": 0.015,    "output": 0.075},
    "claude-haiku-4-5-20251001":  {"input": 0.00025,  "output": 0.00125},
    "gpt-4o":                     {"input": 0.005,    "output": 0.015},
    "gpt-4o-mini":                {"input": 0.00015,  "output": 0.0006},
    "gemini/gemini-pro":          {"input": 0.00125,  "output": 0.00375},
}


@dataclass
class LLMResult:
    """Typed return value from every LLM call."""
    content:       str
    model:         str
    tokens_input:  int   = 0
    tokens_output: int   = 0
    cost_usd:      float = 0.0
    cached:        bool  = False    # True if Anthropic prefix-cache hit
    duration_ms:   int   = 0


# ─── Provider resolver ────────────────────────────────────────────────────────

def _resolve_provider(
    router_cfg: ModelRouterConfig,
    complexity: int,
) -> ProviderConfig:
    """
    Pick the right ProviderConfig for the requested complexity level.
    Falls back: specific tier → default → env-var fallback.
    """
    if router_cfg.default:
        return router_cfg.default

    if complexity <= 3 and router_cfg.simple:
        return router_cfg.simple
    if complexity <= 6 and router_cfg.medium:
        return router_cfg.medium
    if router_cfg.complex:
        return router_cfg.complex

    # Last resort: pull from environment (useful for dev)
    fallback_model = os.getenv("DEFAULT_LLM_MODEL", "ollama/llama3.2")
    fallback_base  = os.getenv("DEFAULT_LLM_API_BASE", "http://localhost:11434")
    return ProviderConfig(model=fallback_model, api_base=fallback_base)


# ─── Cost estimator ───────────────────────────────────────────────────────────

def _estimate_cost(model: str, tokens_in: int, tokens_out: int) -> float:
    """
    Return estimated USD cost for a call.
    Local/Ollama models always return 0.0.
    """
    if model.startswith("ollama/") or "localhost" in model:
        return 0.0

    # Strip provider prefix (e.g. "anthropic/claude-..." → "claude-...")
    bare = model.split("/")[-1] if "/" in model else model
    rates = _COST_TABLE.get(bare)
    if not rates:
        return 0.0

    return (tokens_in / 1000 * rates["input"]) + (tokens_out / 1000 * rates["output"])


# ─── System-prompt builder with Anthropic prefix-caching ─────────────────────

def _build_system(system_prompt: str, model: str) -> Any:
    """
    For Anthropic models inject cache_control so the system prompt is
    cached for 5 minutes — up to 90 % cost reduction on repeated calls.
    For all other providers return a plain string.
    """
    if "claude" in model.lower():
        return [
            {
                "type": "text",
                "text": system_prompt,
                "cache_control": {"type": "ephemeral"},
            }
        ]
    return system_prompt


# ═══════════════════════════════════════════════════════════════════════════════
# PUBLIC INTERFACE
# ═══════════════════════════════════════════════════════════════════════════════

async def complete(
    messages:     list[dict],
    router_cfg:   ModelRouterConfig,
    system:       Optional[str] = None,
    complexity:   int           = 5,
    temperature:  float         = 0.7,
    max_tokens:   int           = 1024,
    tools:        Optional[list[dict]] = None,
    response_format: Optional[dict]    = None,
) -> LLMResult:
    """
    Make a single LLM call through whatever provider the user configured.

    Parameters
    ----------
    messages     : chat history in OpenAI format [{"role": ..., "content": ...}]
    router_cfg   : user's ModelRouterConfig (their own keys/endpoints)
    system       : optional system prompt (gets prefix-cached on Anthropic)
    complexity   : 1–10, used to select the right tier from router_cfg
    tools        : optional tool schemas for function/tool calling
    response_format: e.g. {"type": "json_object"} for structured output
    """
    provider   = _resolve_provider(router_cfg, complexity)
    model      = provider.model
    api_base   = provider.api_base
    api_key    = provider.api_key

    # Build kwargs — only pass non-None values so LiteLLM doesn't choke
    kwargs: dict[str, Any] = dict(
        model       = model,
        messages    = messages,
        temperature = temperature,
        max_tokens  = max_tokens,
    )
    if api_base:
        kwargs["api_base"] = api_base
    if api_key:
        kwargs["api_key"] = api_key
    if system:
        kwargs["system"] = _build_system(system, model)
    if tools:
        kwargs["tools"] = tools
    if response_format:
        kwargs["response_format"] = response_format

    t0 = time.monotonic()
    try:
        response = await acompletion(**kwargs)
    except Exception as exc:
        logger.error("[LLM] call failed model=%s err=%s", model, exc)
        raise

    duration_ms   = int((time.monotonic() - t0) * 1000)
    usage         = getattr(response, "usage", None)
    tokens_in     = getattr(usage, "prompt_tokens",     0) if usage else 0
    tokens_out    = getattr(usage, "completion_tokens", 0) if usage else 0
    content       = response.choices[0].message.content or ""

    # Detect Anthropic cache hit from response metadata
    cache_hit = False
    if usage and hasattr(usage, "cache_read_input_tokens"):
        cache_hit = (usage.cache_read_input_tokens or 0) > 0

    cost = _estimate_cost(model, tokens_in, tokens_out)

    logger.info(
        "[LLM] model=%s in=%d out=%d cost=$%.5f cache=%s dur=%dms",
        model, tokens_in, tokens_out, cost, cache_hit, duration_ms,
    )

    return LLMResult(
        content      = content,
        model        = model,
        tokens_input = tokens_in,
        tokens_output= tokens_out,
        cost_usd     = cost,
        cached       = cache_hit,
        duration_ms  = duration_ms,
    )


async def stream(
    messages:   list[dict],
    router_cfg: ModelRouterConfig,
    system:     Optional[str] = None,
    complexity: int           = 5,
    temperature: float        = 0.7,
    max_tokens: int           = 1024,
) -> AsyncIterator[str]:
    """
    Streaming version — yields text chunks as they arrive.
    Use with FastAPI's StreamingResponse.
    """
    provider = _resolve_provider(router_cfg, complexity)
    kwargs: dict[str, Any] = dict(
        model       = provider.model,
        messages    = messages,
        temperature = temperature,
        max_tokens  = max_tokens,
        stream      = True,
    )
    if provider.api_base:
        kwargs["api_base"] = provider.api_base
    if provider.api_key:
        kwargs["api_key"] = provider.api_key
    if system:
        kwargs["system"] = _build_system(system, provider.model)

    response = await acompletion(**kwargs)
    async for chunk in response:
        delta = chunk.choices[0].delta
        if delta and delta.content:
            yield delta.content


async def embed(
    text:       str,
    router_cfg: ModelRouterConfig,
) -> list[float]:
    """
    Generate an embedding vector using the user's provider.
    Falls back to Ollama nomic-embed-text if no embedding model configured.
    Used by: semantic cache, RAG engine.
    """
    provider = _resolve_provider(router_cfg, complexity=1)
    model    = provider.model

    # Map chat model → embedding model for known providers
    embed_model = _chat_to_embed_model(model)

    kwargs: dict[str, Any] = dict(model=embed_model, input=text)
    if provider.api_base:
        kwargs["api_base"] = provider.api_base
    if provider.api_key:
        kwargs["api_key"] = provider.api_key

    try:
        response = await litellm.aembedding(**kwargs)
        return response.data[0]["embedding"]
    except Exception:
        # Hard fallback: Ollama nomic-embed-text (free, local)
        fallback_base = os.getenv("DEFAULT_LLM_API_BASE", "http://localhost:11434")
        response = await litellm.aembedding(
            model    = "ollama/nomic-embed-text",
            input    = text,
            api_base = fallback_base,
        )
        return response.data[0]["embedding"]


def _chat_to_embed_model(chat_model: str) -> str:
    """Map a chat model name to an appropriate embedding model."""
    m = chat_model.lower()
    if "ollama/" in m:
        return "ollama/nomic-embed-text"   # best free local embedding model
    if "claude" in m:
        return "voyage/voyage-3"           # Anthropic's embedding partner
    if "gpt" in m or "openai" in m:
        return "openai/text-embedding-3-small"
    if "gemini" in m:
        return "gemini/text-embedding-004"
    return "ollama/nomic-embed-text"       # safe default

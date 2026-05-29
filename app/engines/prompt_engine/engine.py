# app/engines/prompt_engine/engine.py
# ─────────────────────────────────────────────────────────────────────────────
# Prompt Engine — single LLM call driven entirely by the user's config.
#
# What the user controls (zero hardcoding on our side):
#   • system_prompt  — full system instructions
#   • user_template  — prompt with {{variable}} placeholders
#   • variables      — list of expected variable names
#   • output_schema  — optional JSON schema for structured output
#   • complexity     — drives model routing (1 = cheapest, 10 = most powerful)
#   • temperature / max_tokens
#
# Cost path:
#   1. Check semantic cache  (embedding similarity)
#   2. Count tokens; trim if over context limit
#   3. Call LLM via core/llm.py  (Anthropic prefix-caching on system prompt)
#   4. Store result in cache

from __future__ import annotations

import json
import logging
from typing import Any

from app.engines.base       import BaseEngine
from app.core               import llm, cache, token_manager
from app.models.schemas     import ModelRouterConfig, PromptEngineConfig

logger = logging.getLogger(__name__)


class PromptEngine(BaseEngine):

    def validate_config(self, raw: dict) -> PromptEngineConfig:
        return PromptEngineConfig(**raw)

    async def run(
        self,
        config:     PromptEngineConfig,
        input_data: dict,
        router_cfg: ModelRouterConfig,
    ) -> Any:
        """
        1. Fill template variables
        2. Check cache
        3. Build messages
        4. Call LLM
        5. Parse output (plain text OR structured JSON)
        6. Store in cache
        """
        # ── 1. Fill template ─────────────────────────────────────────────────
        # Merge input.input into variables under the key "input" for convenience
        variables = {"input": input_data.get("input", ""), **input_data.get("variables", {})}
        user_prompt = token_manager.fill_template(config.user_template, variables)

        # ── 2. Semantic cache check ───────────────────────────────────────────
        # Use flow-scoped cache so different flows don't share results
        flow_id = input_data.get("_flow_id", "prompt")
        embedding = await llm.embed(user_prompt, router_cfg)
        cached = await cache.get(flow_id, user_prompt, embedding)
        if cached is not None:
            return _parse_output(cached, config.output_schema)

        # ── 3. Token budget check ─────────────────────────────────────────────
        provider    = llm._resolve_provider(router_cfg, config.complexity)
        ctx_limit   = token_manager.context_limit(provider.model)
        max_ctx     = ctx_limit - config.max_tokens - 50   # leave room for output
        user_prompt = token_manager.trim_text(user_prompt, max_ctx)

        # ── 4. Build messages ─────────────────────────────────────────────────
        messages = [{"role": "user", "content": user_prompt}]

        # If user wants structured JSON output, append instruction
        response_format = None
        if config.output_schema:
            messages.append({
                "role": "user",
                "content": f"Respond ONLY with valid JSON matching this schema:\n{json.dumps(config.output_schema)}",
            })
            response_format = {"type": "json_object"}

        # ── 5. LLM call ───────────────────────────────────────────────────────
        result = await llm.complete(
            messages        = messages,
            router_cfg      = router_cfg,
            system          = config.system_prompt,
            complexity      = config.complexity,
            temperature     = config.temperature,
            max_tokens      = config.max_tokens,
            response_format = response_format,
        )

        # ── 6. Cache and return ───────────────────────────────────────────────
        await cache.set(flow_id, user_prompt, result.content, embedding)

        return _parse_output(result.content, config.output_schema)


def _parse_output(raw: str, schema: dict | None) -> Any:
    """Return parsed JSON if schema is set, otherwise plain string."""
    if schema is None:
        return raw
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        logger.warning("[prompt_engine] LLM returned non-JSON despite schema — returning raw")
        return raw

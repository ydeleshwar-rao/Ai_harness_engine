# app/engines/stream_engine/engine.py
# ─────────────────────────────────────────────────────────────────────────────
# Stream Engine — like PromptEngine but streams tokens via SSE.
#
# run()     → standard blocking call (used by /execute)
# astream() → token-by-token async generator (used by /execute/{id}/stream)
#
# SSE format emitted by the API layer:
#   data: {"type":"token",  "content":"Hello"}
#   data: {"type":"token",  "content":" world"}
#   data: {"type":"done",   "model":"claude-sonnet-4-6", "tokens_input":12, "tokens_output":45}

from __future__ import annotations

import logging
from typing import Any, AsyncIterator

from app.engines.base       import BaseEngine
from app.core               import llm, cache, token_manager
from app.models.schemas     import StreamEngineConfig, ModelRouterConfig

logger = logging.getLogger(__name__)


class StreamEngine(BaseEngine):

    def validate_config(self, raw: dict) -> StreamEngineConfig:
        return StreamEngineConfig(**raw)

    async def run(
        self,
        config:     StreamEngineConfig,
        input_data: dict,
        router_cfg: ModelRouterConfig,
    ) -> Any:
        """Non-streaming fallback — collects full response then returns."""
        variables  = {"input": input_data.get("input", ""), **input_data.get("variables", {})}
        user_prompt = token_manager.fill_template(config.user_template, variables)

        flow_id  = input_data.get("_flow_id", "stream")
        embedding = await llm.embed(user_prompt, router_cfg)
        cached = await cache.get(flow_id, user_prompt, embedding)
        if cached is not None:
            return cached

        provider    = llm._resolve_provider(router_cfg, config.complexity)
        ctx_limit   = token_manager.context_limit(provider.model)
        user_prompt = token_manager.trim_text(user_prompt, ctx_limit - config.max_tokens - 50)

        messages = [{"role": "user", "content": user_prompt}]
        result   = await llm.complete(
            messages    = messages,
            router_cfg  = router_cfg,
            system      = config.system_prompt,
            complexity  = config.complexity,
            temperature = config.temperature,
            max_tokens  = config.max_tokens,
        )
        await cache.set(flow_id, user_prompt, result.content, embedding)
        return result.content

    async def astream(
        self,
        config:     StreamEngineConfig,
        input_data: dict,
        router_cfg: ModelRouterConfig,
    ) -> AsyncIterator[str]:
        """True token-by-token streaming via LiteLLM stream=True."""
        variables   = {"input": input_data.get("input", ""), **input_data.get("variables", {})}
        user_prompt = token_manager.fill_template(config.user_template, variables)

        provider    = llm._resolve_provider(router_cfg, config.complexity)
        ctx_limit   = token_manager.context_limit(provider.model)
        user_prompt = token_manager.trim_text(user_prompt, ctx_limit - config.max_tokens - 50)

        messages = [{"role": "user", "content": user_prompt}]

        async for token in llm.stream(
            messages    = messages,
            router_cfg  = router_cfg,
            system      = config.system_prompt,
            complexity  = config.complexity,
            temperature = config.temperature,
            max_tokens  = config.max_tokens,
        ):
            yield token

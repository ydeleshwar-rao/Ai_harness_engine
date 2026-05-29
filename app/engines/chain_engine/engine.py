# app/engines/chain_engine/engine.py
# ─────────────────────────────────────────────────────────────────────────────
# Chain Engine — sequential LLM steps where each step's output feeds the next.
#
# User defines a list of steps.  Each step can reference:
#   {{input}}          — the original user input
#   {{step_name}}      — output from any previous step by name
#   {{variables.key}}  — any variable from the execute request
#
# Example user config:
#   steps:
#     - name: classify
#       prompt_template: "Classify this text: {{input}}"
#       complexity: 2
#     - name: elaborate
#       prompt_template: "The text was classified as {{classify}}. Now elaborate: {{input}}"
#       complexity: 5
#     - name: format
#       prompt_template: "Format this as a bullet list: {{elaborate}}"
#       complexity: 2
#       output_schema: {"type": "array", "items": {"type": "string"}}
#
# Cost notes:
#   • Each step uses complexity-based routing — cheap tasks hit cheap models
#   • System prompt is cached per-step (Anthropic prefix caching)

from __future__ import annotations

import json
import logging
from typing import Any

from app.engines.base    import BaseEngine
from app.core            import llm, token_manager
from app.models.schemas  import ChainEngineConfig, ChainStep, ModelRouterConfig

logger = logging.getLogger(__name__)


class ChainEngine(BaseEngine):

    def validate_config(self, raw: dict) -> ChainEngineConfig:
        return ChainEngineConfig(**raw)

    async def run(
        self,
        config:     ChainEngineConfig,
        input_data: dict,
        router_cfg: ModelRouterConfig,
    ) -> dict[str, Any]:
        """
        Execute each step in order.
        Returns a dict with every step's output so the caller can use any of them.
        The last step's output is also stored under the key "output".
        """
        # Shared context accumulates as steps complete
        ctx: dict[str, Any] = {
            "input": input_data.get("input", ""),
            **input_data.get("variables", {}),
        }

        for step in config.steps:
            logger.info("[chain] running step=%s complexity=%d", step.name, step.complexity)
            ctx[step.name] = await self._run_step(step, ctx, router_cfg)

        # Convenience key — last step's result
        if config.steps:
            ctx["output"] = ctx[config.steps[-1].name]

        return ctx

    async def _run_step(
        self,
        step:       ChainStep,
        ctx:        dict[str, Any],
        router_cfg: ModelRouterConfig,
    ) -> Any:
        # Fill template with accumulated context
        prompt = token_manager.fill_template(step.prompt_template, ctx)

        # Token budget
        provider  = llm._resolve_provider(router_cfg, step.complexity)
        ctx_limit = token_manager.context_limit(provider.model)
        max_ctx   = ctx_limit - step.max_tokens - 50
        prompt    = token_manager.trim_text(prompt, max_ctx)

        messages = [{"role": "user", "content": prompt}]

        response_format = None
        if step.output_schema:
            messages.append({
                "role":    "user",
                "content": f"Respond ONLY with valid JSON matching: {json.dumps(step.output_schema)}",
            })
            response_format = {"type": "json_object"}

        result = await llm.complete(
            messages        = messages,
            router_cfg      = router_cfg,
            complexity      = step.complexity,
            temperature     = step.temperature,
            max_tokens      = step.max_tokens,
            response_format = response_format,
        )

        if step.output_schema:
            try:
                return json.loads(result.content)
            except json.JSONDecodeError:
                return result.content

        return result.content

# app/engines/vision_engine/engine.py
# ─────────────────────────────────────────────────────────────────────────────
# Vision Engine — multimodal (image + text) LLM calls.
#
# Supported providers (via LiteLLM):
#   GPT-4o / GPT-4o-mini      → OpenAI vision
#   claude-3-x / claude-sonnet-4-6 → Anthropic vision
#   gemini/gemini-1.5-pro     → Google vision
#
# Input variables (pass in execute body):
#   image_url    — public image URL   (e.g. "https://example.com/img.jpg")
#   image_base64 — base64-encoded image WITH data URI prefix
#                  (e.g. "data:image/jpeg;base64,/9j/4AAQ...")
#   mime_type    — used when image_base64 is provided (default: "image/jpeg")
#
# Example engine_config:
#   {
#     "system_prompt": "You are an invoice parser.",
#     "user_template": "Extract all line items from this invoice: {{input}}",
#     "output_schema": {"type": "array", "items": {...}}
#   }
#
# Example execute body:
#   {"input": "What is the total?", "variables": {"image_url": "https://..."}}

from __future__ import annotations

import json
import logging
from typing import Any

from app.engines.base    import BaseEngine
from app.core            import llm, token_manager
from app.models.schemas  import VisionEngineConfig, ModelRouterConfig

logger = logging.getLogger(__name__)


class VisionEngine(BaseEngine):

    def validate_config(self, raw: dict) -> VisionEngineConfig:
        return VisionEngineConfig(**raw)

    async def run(
        self,
        config:     VisionEngineConfig,
        input_data: dict,
        router_cfg: ModelRouterConfig,
    ) -> Any:
        """
        Build a multimodal message [text + image] and call the LLM.
        """
        variables   = {"input": input_data.get("input", ""), **input_data.get("variables", {})}
        user_text   = token_manager.fill_template(config.user_template, variables)

        # ── Build image content block ─────────────────────────────────────────
        image_block = _build_image_block(variables)
        if image_block is None:
            return {"error": "No image provided. Set image_url or image_base64 in variables."}

        # ── Construct multimodal message ──────────────────────────────────────
        # OpenAI content-array format — LiteLLM converts to each provider's format
        content: list[dict] = [{"type": "text", "text": user_text}]
        content.append(image_block)

        messages = [{"role": "user", "content": content}]

        # Structured output instruction (appended as text if schema provided)
        response_format = None
        if config.output_schema:
            messages.append({
                "role":    "user",
                "content": f"Respond ONLY with valid JSON matching this schema:\n{json.dumps(config.output_schema)}",
            })
            response_format = {"type": "json_object"}

        # ── LLM call ──────────────────────────────────────────────────────────
        result = await llm.complete(
            messages        = messages,
            router_cfg      = router_cfg,
            system          = config.system_prompt,
            complexity      = config.complexity,
            temperature     = config.temperature,
            max_tokens      = config.max_tokens,
            response_format = response_format,
        )

        return _parse_output(result.content, config.output_schema)


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _build_image_block(variables: dict) -> dict | None:
    """
    Build an OpenAI-style image_url content block from either
    a public URL or a base64-encoded data URI.
    """
    image_url = variables.get("image_url")
    if image_url:
        return {"type": "image_url", "image_url": {"url": image_url, "detail": "auto"}}

    b64 = variables.get("image_base64")
    if b64:
        # Ensure the data URI prefix is present
        if not b64.startswith("data:"):
            mime = variables.get("mime_type", "image/jpeg")
            b64  = f"data:{mime};base64,{b64}"
        return {"type": "image_url", "image_url": {"url": b64, "detail": "auto"}}

    return None


def _parse_output(raw: str, schema: dict | None) -> Any:
    if schema is None:
        return raw
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        logger.warning("[vision_engine] LLM returned non-JSON despite schema — returning raw")
        return raw

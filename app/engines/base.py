# app/engines/base.py
# ─────────────────────────────────────────────────────────────────────────────
# Abstract base that every engine must implement.
# Enforces a single contract:  validate_config() + run()
# Optional override: astream() for token-by-token SSE streaming.

from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Any, AsyncIterator
from app.models.schemas import ModelRouterConfig


class BaseEngine(ABC):
    """
    All engines extend this base.
    The execute pipeline calls:
        1. engine.validate_config(raw_dict) → raises ValueError on bad config
        2. engine.run(config, input_data, router_cfg) → returns output
    For SSE streaming:
        3. engine.astream(config, input_data, router_cfg) → yields str tokens
    """

    @abstractmethod
    def validate_config(self, raw: dict) -> Any:
        """Parse and validate the raw engine_config dict.  Return typed config object."""

    @abstractmethod
    async def run(
        self,
        config:      Any,
        input_data:  dict,
        router_cfg:  ModelRouterConfig,
    ) -> Any:
        """Execute the engine and return the result (str | dict | list)."""

    async def astream(
        self,
        config:     Any,
        input_data: dict,
        router_cfg: ModelRouterConfig,
    ) -> AsyncIterator[str]:
        """
        Yield text tokens one by one.
        Default: runs run() and yields the full result as one chunk.
        Override in streaming-capable engines for true token-by-token output.
        """
        result = await self.run(config, input_data, router_cfg)
        yield result if isinstance(result, str) else str(result)

# app/api/execute.py
# ─────────────────────────────────────────────────────────────────────────────
# The core execution pipeline — runs ANY flow type through one endpoint.
#
# POST /execute/{flow_id}
#
# Pipeline:
#   1. Load flow config from Supabase
#   2. Resolve the right engine (prompt / chain / rag / agent)
#   3. Validate engine_config
#   4. Run through cost optimisation layers (cache → token → route → LLM)
#   5. Log execution (tokens, cost, duration)
#   6. Return result

from __future__ import annotations

import logging
import time
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request

from app.models.schemas  import ExecuteRequest, ExecuteResponse
from app.storage         import flow_store
from app.engines.prompt_engine.engine import PromptEngine
from app.engines.chain_engine.engine  import ChainEngine
from app.engines.rag_engine.engine    import RagEngine
from app.engines.agent_engine.engine  import AgentEngine
from app.models.schemas  import ModelRouterConfig
from app.core            import llm as llm_core

logger = logging.getLogger(__name__)
router = APIRouter(tags=["Execute"])

# ─── Engine registry — add new engines here as the platform grows ─────────────
_ENGINES = {
    "prompt": PromptEngine(),
    "chain":  ChainEngine(),
    "rag":    RagEngine(),
    "agent":  AgentEngine(),
}


def _get_user_id(request: Request) -> str:
    """Extract user_id from request state (set by auth middleware)."""
    return getattr(request.state, "user_id", "anonymous")


# ─── Main execute endpoint ────────────────────────────────────────────────────

@router.post("/execute/{flow_id}", response_model=ExecuteResponse)
async def execute_flow(
    flow_id: str,
    body:    ExecuteRequest,
    request: Request,
):
    """
    Execute any AI flow by ID.
    The engine type and all configuration come from the saved flow.
    """
    user_id = _get_user_id(request)

    # ── 1. Load flow ──────────────────────────────────────────────────────────
    flow = flow_store.get_flow(flow_id, user_id)
    if not flow:
        raise HTTPException(status_code=404, detail="Flow not found")
    if not flow["is_active"]:
        raise HTTPException(status_code=403, detail="Flow is not active")

    return await _run_flow(flow, body, user_id)


async def _run_flow(
    flow:    dict,
    body:    ExecuteRequest,
    user_id: str,
) -> ExecuteResponse:
    """Shared execution logic used by both /execute and /webhooks."""
    flow_id     = flow["id"]
    engine_type = flow["engine_type"]

    engine = _ENGINES.get(engine_type)
    if not engine:
        raise HTTPException(status_code=400, detail=f"Unknown engine type: {engine_type}")

    # ── 2. Parse provider + engine config ────────────────────────────────────
    try:
        router_cfg    = ModelRouterConfig(**flow["provider"])
        engine_config = engine.validate_config(flow["engine_config"])
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Invalid flow config: {exc}")

    # ── 3. Build input data dict ──────────────────────────────────────────────
    input_data = {
        "input":     body.input,
        "variables": body.variables,
        "_flow_id":  flow_id,          # used by cache to scope results
    }

    # ── 4. Run engine ─────────────────────────────────────────────────────────
    t0      = time.monotonic()
    status  = "success"
    error   = None
    output: Any = None

    try:
        output = await engine.run(engine_config, input_data, router_cfg)
    except Exception as exc:
        logger.exception("[execute] flow=%s engine=%s failed", flow_id, engine_type)
        status = "failed"
        error  = str(exc)
        output = {"error": error}

    duration_ms = int((time.monotonic() - t0) * 1000)

    # ── 5. Resolve metadata (best-effort — may not be available for cache hits) ──
    # We default to zero costs for cache hits (they bypass the LLM entirely)
    cache_hit     = isinstance(output, dict) and output.get("cache_hit", False)
    provider_cfg  = llm_core._resolve_provider(router_cfg, 5)
    model_used    = provider_cfg.model
    tokens_input  = 0
    tokens_output = 0
    cost_usd      = 0.0

    # ── 6. Log execution ──────────────────────────────────────────────────────
    execution = flow_store.log_execution(
        flow_id       = flow_id,
        user_id       = user_id,
        input_data    = input_data,
        output        = output,
        model_used    = model_used,
        tokens_input  = tokens_input,
        tokens_output = tokens_output,
        cost_usd      = cost_usd,
        cache_hit     = cache_hit,
        duration_ms   = duration_ms,
        status        = status,
        error         = error,
    )

    if status == "failed":
        raise HTTPException(status_code=500, detail=error)

    return ExecuteResponse(
        flow_id       = flow_id,
        execution_id  = execution["id"],
        output        = output,
        model_used    = model_used,
        tokens_input  = tokens_input,
        tokens_output = tokens_output,
        cost_usd      = cost_usd,
        cache_hit     = cache_hit,
        duration_ms   = duration_ms,
        status        = status,
    )


# ─── Expose _run_flow for webhooks router ─────────────────────────────────────
run_flow = _run_flow

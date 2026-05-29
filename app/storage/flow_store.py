# app/storage/flow_store.py
# ─────────────────────────────────────────────────────────────────────────────
# All Supabase CRUD for AI flows and their execution logs.
# No AI logic here — pure data access.

from __future__ import annotations

import logging
import os
import secrets
import time
from typing import Any, Optional

from supabase import create_client, Client

logger = logging.getLogger(__name__)

_sb: Optional[Client] = None

def _get_sb() -> Client:
    global _sb
    if _sb is None:
        url = os.getenv("SUPABASE_URL", "")
        key = os.getenv("SUPABASE_SERVICE_KEY", "")
        if not url or not key:
            raise RuntimeError("SUPABASE_URL / SUPABASE_SERVICE_KEY not set")
        _sb = create_client(url, key)
    return _sb


# ═══════════════════════════════════════════════════════════════════════════════
# FLOWS
# ═══════════════════════════════════════════════════════════════════════════════

def create_flow(user_id: str, payload: dict) -> dict:
    data = {
        "user_id":       user_id,
        "name":          payload["name"],
        "description":   payload.get("description"),
        "engine_type":   payload["engine_type"],
        "provider":      payload["provider"],
        "engine_config": payload["engine_config"],
        "webhook_token": secrets.token_urlsafe(24),
        "is_active":     payload.get("is_active", True),
    }
    result = _get_sb().table("ai_flows").insert(data).select().single().execute()
    return result.data


def get_flow(flow_id: str, user_id: str) -> Optional[dict]:
    result = (
        _get_sb()
        .table("ai_flows")
        .select("*")
        .eq("id", flow_id)
        .eq("user_id", user_id)
        .single()
        .execute()
    )
    return result.data


def get_flow_by_webhook_token(token: str) -> Optional[dict]:
    result = (
        _get_sb()
        .table("ai_flows")
        .select("*")
        .eq("webhook_token", token)
        .eq("is_active", True)
        .single()
        .execute()
    )
    return result.data


def list_flows(user_id: str) -> list[dict]:
    result = (
        _get_sb()
        .table("ai_flows")
        .select("id, name, description, engine_type, webhook_token, is_active, created_at, updated_at")
        .eq("user_id", user_id)
        .order("updated_at", desc=True)
        .execute()
    )
    return result.data or []


def update_flow(flow_id: str, user_id: str, patch: dict) -> Optional[dict]:
    allowed = {"name", "description", "provider", "engine_config", "is_active"}
    data    = {k: v for k, v in patch.items() if k in allowed and v is not None}
    if not data:
        return get_flow(flow_id, user_id)

    result = (
        _get_sb()
        .table("ai_flows")
        .update(data)
        .eq("id", flow_id)
        .eq("user_id", user_id)
        .select()
        .single()
        .execute()
    )
    return result.data


def delete_flow(flow_id: str, user_id: str) -> bool:
    _get_sb().table("ai_flows").delete().eq("id", flow_id).eq("user_id", user_id).execute()
    return True


# ═══════════════════════════════════════════════════════════════════════════════
# EXECUTIONS  — log every run for observability + cost tracking
# ═══════════════════════════════════════════════════════════════════════════════

def log_execution(
    flow_id:      str,
    user_id:      str,
    input_data:   dict,
    output:       Any,
    model_used:   str,
    tokens_input: int,
    tokens_output: int,
    cost_usd:     float,
    cache_hit:    bool,
    duration_ms:  int,
    status:       str,
    error:        Optional[str] = None,
) -> dict:
    data = {
        "flow_id":       flow_id,
        "user_id":       user_id,
        "input":         input_data,
        "output":        output if isinstance(output, (dict, list)) else {"result": output},
        "model_used":    model_used,
        "tokens_input":  tokens_input,
        "tokens_output": tokens_output,
        "cost_usd":      round(cost_usd, 6),
        "cache_hit":     cache_hit,
        "duration_ms":   duration_ms,
        "status":        status,
        "error":         error,
    }
    result = _get_sb().table("ai_flow_executions").insert(data).select().single().execute()
    return result.data


def get_executions(flow_id: str, user_id: str, limit: int = 50) -> list[dict]:
    result = (
        _get_sb()
        .table("ai_flow_executions")
        .select("id, status, model_used, tokens_input, tokens_output, cost_usd, cache_hit, duration_ms, created_at, error")
        .eq("flow_id", flow_id)
        .eq("user_id", user_id)
        .order("created_at", desc=True)
        .limit(limit)
        .execute()
    )
    return result.data or []

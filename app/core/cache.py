# app/core/cache.py
# ─────────────────────────────────────────────────────────────────────────────
# Two-level semantic cache — saves LLM tokens by reusing past results.
#
# Level 1 — Exact cache (in-memory dict)
#   Key : sha256(flow_id + normalised input)
#   TTL : EXACT_CACHE_TTL_S (default 5 min)
#   Hit : instant, zero DB round-trip
#
# Level 2 — Semantic cache (Supabase pgvector)
#   Key : cosine similarity of input embedding vs stored embeddings
#   TTL : SEMANTIC_CACHE_TTL_S (default 1 hour)
#   Hit : ~10 ms, no LLM call needed
#
# If both miss  → LLM is called → result stored in both levels.
# If semantic hit → result returned + exact cache warmed.
#
# Cost impact: 15–40 % of LLM calls eliminated.

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from typing import Optional

from supabase import create_client, Client

logger = logging.getLogger(__name__)

# ─── Config from env ─────────────────────────────────────────────────────────
_SUPABASE_URL = os.getenv("SUPABASE_URL", "")
_SUPABASE_KEY = os.getenv("SUPABASE_SERVICE_KEY", "")

EXACT_CACHE_TTL_S    = int(os.getenv("EXACT_CACHE_TTL_S",    "300"))   # 5 min
SEMANTIC_CACHE_TTL_S = int(os.getenv("SEMANTIC_CACHE_TTL_S", "3600"))  # 1 hr
SEMANTIC_THRESHOLD   = float(os.getenv("SEMANTIC_THRESHOLD", "0.95"))  # cosine sim

# ─── Supabase client (lazy — created once) ───────────────────────────────────
_sb: Optional[Client] = None

def _get_sb() -> Client:
    global _sb
    if _sb is None:
        if not _SUPABASE_URL or not _SUPABASE_KEY:
            raise RuntimeError("SUPABASE_URL / SUPABASE_SERVICE_KEY not set")
        _sb = create_client(_SUPABASE_URL, _SUPABASE_KEY)
    return _sb


# ─── Level-1 exact cache (in-process dict) ───────────────────────────────────

class _ExactCache:
    def __init__(self) -> None:
        self._store: dict[str, tuple[str, float]] = {}  # key → (value, expires_at)

    def _key(self, flow_id: str, text: str) -> str:
        raw = f"{flow_id}::{text.strip().lower()}"
        return hashlib.sha256(raw.encode()).hexdigest()

    def get(self, flow_id: str, text: str) -> Optional[str]:
        key = self._key(flow_id, text)
        entry = self._store.get(key)
        if entry and time.time() < entry[1]:
            return entry[0]
        if entry:
            del self._store[key]   # expired
        return None

    def set(self, flow_id: str, text: str, value: str) -> None:
        key = self._key(flow_id, text)
        self._store[key] = (value, time.time() + EXACT_CACHE_TTL_S)

    def clear_expired(self) -> None:
        now = time.time()
        self._store = {k: v for k, v in self._store.items() if v[1] > now}


_exact_cache = _ExactCache()


# ═══════════════════════════════════════════════════════════════════════════════
# PUBLIC INTERFACE
# ═══════════════════════════════════════════════════════════════════════════════

async def get(
    flow_id:   str,
    input_text: str,
    embedding: Optional[list[float]] = None,
) -> Optional[str]:
    """
    Check both cache levels.  Returns cached output or None.

    Parameters
    ----------
    flow_id    : scope cache per flow so results don't bleed across flows
    input_text : the raw user input
    embedding  : pre-computed vector (pass it to avoid double embedding)
    """
    # ── Level 1: exact ───────────────────────────────────────────────────────
    hit = _exact_cache.get(flow_id, input_text)
    if hit is not None:
        logger.info("[cache] exact hit  flow=%s", flow_id)
        return hit

    # ── Level 2: semantic ────────────────────────────────────────────────────
    if embedding is None:
        return None  # caller didn't provide embedding → skip semantic check

    try:
        sb = _get_sb()
        result = sb.rpc(
            "match_semantic_cache",
            {
                "query_embedding": embedding,
                "flow_id_filter":  flow_id,
                "match_threshold": SEMANTIC_THRESHOLD,
                "match_count":     1,
            },
        ).execute()

        rows = result.data or []
        if rows:
            cached_output = rows[0]["output"]
            logger.info("[cache] semantic hit flow=%s sim=%.3f", flow_id, rows[0].get("similarity", 0))
            # Warm the exact cache so next identical call is instant
            _exact_cache.set(flow_id, input_text, cached_output)
            return cached_output

    except Exception as exc:
        # Cache miss is never fatal — just log and continue
        logger.warning("[cache] semantic lookup failed: %s", exc)

    return None


async def set(
    flow_id:    str,
    input_text: str,
    output:     str,
    embedding:  Optional[list[float]] = None,
) -> None:
    """
    Store result in both cache levels.
    """
    # Level 1 — always
    _exact_cache.set(flow_id, input_text, output)

    # Level 2 — only if we have the embedding
    if embedding is None:
        return

    try:
        sb = _get_sb()
        expires_at = time.time() + SEMANTIC_CACHE_TTL_S
        sb.table("ai_semantic_cache").insert({
            "flow_id":   flow_id,
            "input":     input_text[:2000],   # truncate very long inputs
            "output":    output,
            "embedding": embedding,
            "expires_at": expires_at,
        }).execute()
    except Exception as exc:
        logger.warning("[cache] semantic store failed: %s", exc)

# app/storage/vector_store.py
# ─────────────────────────────────────────────────────────────────────────────
# Supabase pgvector operations — document chunks + semantic cache embeddings.
# Uses the `match_documents` RPC function (defined in Supabase SQL migration).

from __future__ import annotations

import logging
import os
from typing import Optional

from supabase import create_client, Client

logger = logging.getLogger(__name__)

_sb: Optional[Client] = None

def _get_sb() -> Client:
    global _sb
    if _sb is None:
        url = os.getenv("SUPABASE_URL", "")
        key = os.getenv("SUPABASE_SERVICE_KEY", "")
        _sb = create_client(url, key)
    return _sb


# ─── Document chunk storage (for RAG) ────────────────────────────────────────

def store_chunks(flow_id: str, chunks: list[dict]) -> None:
    """
    Persist a list of text chunks + their embeddings.
    Each chunk dict: { content, embedding, metadata }
    """
    rows = [
        {
            "flow_id":   flow_id,
            "content":   c["content"],
            "embedding": c["embedding"],
            "metadata":  c.get("metadata", {}),
        }
        for c in chunks
    ]
    _get_sb().table("ai_embeddings").insert(rows).execute()
    logger.info("[vector_store] stored %d chunks for flow=%s", len(rows), flow_id)


def delete_chunks(flow_id: str) -> None:
    """Remove all embeddings for a flow (e.g. when documents are re-uploaded)."""
    _get_sb().table("ai_embeddings").delete().eq("flow_id", flow_id).execute()


async def similarity_search(
    flow_id:   str,
    embedding: list[float],
    top_k:     int = 4,
) -> list[dict]:
    """
    Find the top_k most semantically similar chunks for the given embedding.
    Calls the `match_documents` Postgres RPC defined in the migration file.
    Returns list of { content, metadata, similarity }.
    """
    try:
        result = _get_sb().rpc(
            "match_documents",
            {
                "query_embedding": embedding,
                "flow_id_filter":  flow_id,
                "match_count":     top_k,
            },
        ).execute()
        return result.data or []
    except Exception as exc:
        logger.error("[vector_store] similarity_search failed: %s", exc)
        return []

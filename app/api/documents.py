# app/api/documents.py
# ─────────────────────────────────────────────────────────────────────────────
# Document upload + indexing for the RAG engine.
#
# POST /documents/{flow_id}   — upload a file (PDF, TXT, MD, DOCX)
# DELETE /documents/{flow_id} — remove all documents from a flow
#
# Pipeline for each uploaded file:
#   1. Extract raw text (PDF → pdfplumber, others → plain read)
#   2. Split into chunks (user's chunk_size from RAG config)
#   3. Embed each chunk via the flow's configured LLM provider
#   4. Store embeddings in Supabase pgvector

from __future__ import annotations

import io
import logging
from typing import Optional

from fastapi import APIRouter, File, HTTPException, Request, UploadFile

from app.models.schemas import ModelRouterConfig, RagEngineConfig
from app.storage        import flow_store, vector_store
from app.core           import llm as llm_core, token_manager

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/documents", tags=["Documents"])


def _uid(request: Request) -> str:
    return getattr(request.state, "user_id", "anonymous")


# ─── Text extractors ──────────────────────────────────────────────────────────

def _extract_pdf(data: bytes) -> str:
    try:
        import pdfplumber
        with pdfplumber.open(io.BytesIO(data)) as pdf:
            return "\n".join(p.extract_text() or "" for p in pdf.pages)
    except ImportError:
        raise HTTPException(500, "pdfplumber not installed — add it to requirements.txt")


def _extract_text(data: bytes, mime: str) -> str:
    if "pdf" in mime:
        return _extract_pdf(data)
    # TXT, MD, DOCX (basic), or unknown — decode as UTF-8
    try:
        return data.decode("utf-8", errors="ignore")
    except Exception:
        raise HTTPException(422, "Could not decode file as text")


# ─── Chunking ─────────────────────────────────────────────────────────────────

def _split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """
    Simple sliding-window chunker.
    Tries to break on paragraph boundaries first, then hard-splits by token count.
    """
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: list[str] = []
    current = ""

    for para in paragraphs:
        candidate = (current + "\n\n" + para).strip()
        if token_manager.count(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.append(current)
            # Para itself might be huge — hard-split it
            if token_manager.count(para) > chunk_size:
                words = para.split()
                buf   = ""
                for w in words:
                    if token_manager.count(buf + " " + w) > chunk_size:
                        if buf:
                            chunks.append(buf.strip())
                        buf = w
                    else:
                        buf = (buf + " " + w).strip()
                if buf:
                    current = buf
                else:
                    current = ""
            else:
                current = para

    if current:
        chunks.append(current)

    return chunks


# ─── Routes ───────────────────────────────────────────────────────────────────

@router.post("/{flow_id}")
async def upload_document(
    flow_id:  str,
    request:  Request,
    file:     UploadFile = File(...),
):
    """
    Upload a document to a RAG flow.
    Chunks and embeds it using the flow's configured LLM provider.
    """
    user_id = _uid(request)
    flow    = flow_store.get_flow(flow_id, user_id)
    if not flow:
        raise HTTPException(404, "Flow not found")
    if flow["engine_type"] != "rag":
        raise HTTPException(400, "Only RAG flows support document upload")

    # Parse RAG config to get chunk settings
    try:
        rag_cfg    = RagEngineConfig(**flow["engine_config"])
        router_cfg = ModelRouterConfig(**flow["provider"])
    except Exception as exc:
        raise HTTPException(422, f"Invalid flow config: {exc}")

    # Read file
    data     = await file.read()
    mime     = file.content_type or ""
    raw_text = _extract_text(data, mime)

    if not raw_text.strip():
        raise HTTPException(422, "No text could be extracted from the file")

    # Chunk
    chunks = _split_text(raw_text, rag_cfg.chunk_size, rag_cfg.chunk_overlap)
    logger.info("[documents] flow=%s file=%s chunks=%d", flow_id, file.filename, len(chunks))

    # Embed each chunk
    embedded: list[dict] = []
    for i, chunk in enumerate(chunks):
        try:
            emb = await llm_core.embed(chunk, router_cfg)
            embedded.append({
                "content":   chunk,
                "embedding": emb,
                "metadata":  {"filename": file.filename, "chunk_index": i},
            })
        except Exception as exc:
            logger.warning("[documents] embed failed chunk=%d: %s", i, exc)

    if not embedded:
        raise HTTPException(500, "All chunks failed to embed")

    # Store in pgvector
    vector_store.store_chunks(flow_id, embedded)

    # Update document record
    flow_store._get_sb().table("ai_flow_documents").insert({
        "flow_id":     flow_id,
        "user_id":     user_id,
        "filename":    file.filename,
        "file_type":   mime,
        "chunk_count": len(embedded),
        "status":      "ready",
    }).execute()

    return {
        "flow_id":     flow_id,
        "filename":    file.filename,
        "chunks":      len(embedded),
        "status":      "indexed",
    }


@router.delete("/{flow_id}", status_code=204)
def delete_documents(flow_id: str, request: Request):
    """Remove all document embeddings from a RAG flow."""
    user_id = _uid(request)
    flow    = flow_store.get_flow(flow_id, user_id)
    if not flow:
        raise HTTPException(404, "Flow not found")

    vector_store.delete_chunks(flow_id)
    flow_store._get_sb().table("ai_flow_documents").delete().eq("flow_id", flow_id).execute()


@router.get("/{flow_id}")
def list_documents(flow_id: str, request: Request):
    """List all indexed documents for a flow."""
    user_id = _uid(request)
    result  = flow_store._get_sb().table("ai_flow_documents").select("*").eq("flow_id", flow_id).eq("user_id", user_id).execute()
    return result.data or []

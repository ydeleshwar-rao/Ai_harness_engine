# app/engines/rag_engine/engine.py
# ─────────────────────────────────────────────────────────────────────────────
# RAG Engine — Retrieval-Augmented Generation.
#
# User uploads documents to their flow via POST /documents/{flow_id}.
# When they ask a question, this engine:
#   1. Embeds the question
#   2. Searches Supabase pgvector for relevant chunks
#   3. Builds a grounded context window
#   4. Calls the LLM with: system_prompt + context + question
#
# Everything is user-configurable:
#   • system_prompt  — how the LLM should behave with the context
#   • chunk_size     — how documents are split
#   • top_k          — how many chunks to retrieve
#   • complexity     — drives model routing
#
# Cost notes:
#   • Semantic cache at query level (avoids repeated RAG for same question)
#   • Only top_k chunks sent to LLM (not the full document)
#   • Token trimming on retrieved context before send

from __future__ import annotations

import logging
from typing import Any

from app.engines.base    import BaseEngine
from app.core            import llm, cache, token_manager
from app.models.schemas  import RagEngineConfig, ModelRouterConfig
from app.storage         import vector_store

logger = logging.getLogger(__name__)

# Injected into retrieved context to clearly separate chunks
_CHUNK_SEPARATOR = "\n\n---\n\n"


class RagEngine(BaseEngine):

    def validate_config(self, raw: dict) -> RagEngineConfig:
        return RagEngineConfig(**raw)

    async def run(
        self,
        config:     RagEngineConfig,
        input_data: dict,
        router_cfg: ModelRouterConfig,
    ) -> Any:
        question = input_data.get("input", "")
        flow_id  = input_data.get("_flow_id", "rag")

        if not question.strip():
            return {"answer": "No question provided.", "sources": []}

        # ── 1. Embed the question ─────────────────────────────────────────────
        embedding = await llm.embed(question, router_cfg)

        # ── 2. Semantic cache check ───────────────────────────────────────────
        cached = await cache.get(flow_id, question, embedding)
        if cached is not None:
            return {"answer": cached, "sources": [], "cache_hit": True}

        # ── 3. Retrieve relevant chunks from pgvector ─────────────────────────
        chunks = await vector_store.similarity_search(
            flow_id   = flow_id,
            embedding = embedding,
            top_k     = config.top_k,
        )

        if not chunks:
            answer = "I don't have any documents to answer this question. Please upload documents first."
            return {"answer": answer, "sources": []}

        # ── 4. Build context string ───────────────────────────────────────────
        context_parts = [c["content"] for c in chunks]
        context_str   = _CHUNK_SEPARATOR.join(context_parts)

        # Token budget: reserve space for question + output
        provider  = llm._resolve_provider(router_cfg, config.complexity)
        ctx_limit = token_manager.context_limit(provider.model)
        max_ctx   = ctx_limit - config.max_tokens - token_manager.count(question) - 200
        context_str = token_manager.trim_text(context_str, max_ctx)

        # ── 5. Build messages ─────────────────────────────────────────────────
        messages = [
            {
                "role":    "user",
                "content": f"Context:\n{context_str}\n\nQuestion: {question}",
            }
        ]

        # ── 6. LLM call ───────────────────────────────────────────────────────
        result = await llm.complete(
            messages   = messages,
            router_cfg = router_cfg,
            system     = config.system_prompt,
            complexity = config.complexity,
            temperature= config.temperature,
            max_tokens = config.max_tokens,
        )

        # ── 7. Cache and return ───────────────────────────────────────────────
        await cache.set(flow_id, question, result.content, embedding)

        sources = [
            {"content": c["content"][:200], "metadata": c.get("metadata", {})}
            for c in chunks
        ]

        return {
            "answer":     result.content,
            "sources":    sources,
            "cache_hit":  False,
        }

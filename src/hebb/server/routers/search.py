"""Memory search endpoint."""

from __future__ import annotations

import time

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from hebb.config.settings import Settings
from hebb.config.tracking import active_projects
from hebb.embedding.base import EmbeddingProvider
from hebb.models.memory import MemoryQuery, SearchResponse
from hebb.retrieval.searcher import MemorySearcher
from hebb.server.dependencies import get_embedder, get_memory_store, get_searcher, get_settings
from hebb.storage.base import MemoryStore
from hebb.utils.audit_log import summarize_hits, write_audit_event

router = APIRouter()


class EmbedRequest(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=64)


class EmbedResponse(BaseModel):
    embeddings: list[list[float]]
    dim: int


@router.post("/embed", response_model=EmbedResponse)
async def embed_texts(
    req: EmbedRequest,
    embedder: EmbeddingProvider = Depends(get_embedder),
) -> EmbedResponse:
    """Compute embeddings using the daemon's already-loaded embedding model."""
    texts = [t for t in req.texts if t.strip()]
    if not texts:
        raise HTTPException(status_code=400, detail="texts must contain at least one non-empty string")
    vectors = await embedder.embed_batch(texts)
    dim = len(vectors[0]) if vectors else 0
    return EmbedResponse(embeddings=vectors, dim=dim)


@router.post("/search", response_model=SearchResponse)
async def search_memories(
    query: MemoryQuery,
    searcher: MemorySearcher = Depends(get_searcher),
    settings: Settings = Depends(get_settings),
    store: MemoryStore = Depends(get_memory_store),
) -> SearchResponse:
    """Hybrid search.

    Composite-score weights fall back to the configured global defaults
    (``weight_*`` in hebb.json) for any weight the request did not set
    explicitly — so callers like the recall hook honour the user's tuning,
    while the console Search sliders still override per query.
    """
    updates: dict[str, object] = {
        field: getattr(settings, field)
        for field in ("weight_recency", "weight_importance", "weight_relevance")
        if field not in query.model_fields_set
    }
    # Strict recall surfaces (hook, MCP) opt in via ``strict_recall`` rather
    # than hardcoding a number — the floor lives in server config so the
    # console Settings edit is the single source of truth. An explicit
    # ``min_score`` on the request still wins.
    if query.strict_recall and "min_score" not in query.model_fields_set:
        updates["min_score"] = settings.recall_min_score
    if query.strict_recall and "final_min_score" not in query.model_fields_set:
        updates["final_min_score"] = settings.recall_final_min_score
    if query.engineering_project and query.engineering_project not in active_projects(settings, query.engineering_project):
        updates["engineering_project"] = None
    if updates:
        query = query.model_copy(update=updates)
    t0 = time.perf_counter()
    response = await searcher.search(query)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    write_audit_event(
        "api_search",
        {
            "query": query.query[:200],
            "partition_ids": query.partition_ids,
            "top_k": query.top_k,
            "strict_recall": query.strict_recall,
            "min_score": query.min_score,
            "final_min_score": query.final_min_score,
            "weights": {
                "recency": query.weight_recency,
                "importance": query.weight_importance,
                "relevance": query.weight_relevance,
            },
            "elapsed_ms": elapsed_ms,
            "hit_count": len(response.results),
            "hits": summarize_hits(response.results, limit=5),
        },
    )

    # Retrieval-induced strengthening: bump access for the memories we just
    # surfaced so the forgetting TTL / recency ranking treat them as alive
    # (the "use it or lose it" loop the search path otherwise never closed).
    # In-process recall during consolidation calls the searcher directly and
    # bypasses this. Gated on ``strict_recall`` so only genuine agent recall
    # (Claude Code hook / MCP, which opt in) strengthens — plain REST /search,
    # i.e. console browsing and ad-hoc queries, must NOT bias recency/forgetting
    # just by being looked at. Master switch off under benchmarks. (recall F8)
    if settings.recall_strengthening_enabled and query.strict_recall and response.results:
        await store.update_access_batch([r.memory.id for r in response.results])

    return response

"""Memory search endpoint."""

from __future__ import annotations

import asyncio
import logging
import math
import time
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from hebb.config.settings import Settings
from hebb.config.tracking import active_projects
from hebb.embedding.base import EmbeddingProvider
from hebb.models.memory import Memory, MemoryMetadata, MemoryQuery, MemorySearchResult, SearchResponse
from hebb.retrieval.federated import (
    excluded_knowledge_projects,
    merge_federated_candidates,
    search_knowledge_sidecar,
)
from hebb.retrieval.searcher import MemorySearcher
from hebb.server.dependencies import get_embedder, get_memory_store, get_searcher, get_settings
from hebb.storage.base import MemoryStore
from hebb.utils.audit_log import summarize_hits, write_audit_event

logger = logging.getLogger(__name__)
router = APIRouter()

_AKARI_PARTITION_ID = "akari_mem"


def _safe_unit_score(value: Any, *, default: float) -> float:
    """Return a finite score clamped to ``[0.0, 1.0]``, or ``default`` when invalid."""
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        return max(0.0, min(1.0, float(value)))
    return default


def _parse_sidecar_tags(raw_tags: Any) -> list[str]:
    if isinstance(raw_tags, list):
        return [str(t).strip() for t in raw_tags if str(t).strip()]
    if isinstance(raw_tags, str):
        return [t.strip() for t in raw_tags.split(",") if t.strip()]
    return []


def _sidecar_candidate_to_result(candidate: Any) -> MemorySearchResult | None:
    """Convert a normalized ``akari_mem`` candidate dict into a ``MemorySearchResult``."""
    if not isinstance(candidate, dict):
        return None
    mem_dict = candidate.get("memory")
    if not isinstance(mem_dict, dict):
        return None

    content = str(mem_dict.get("content") or "").strip()
    if not content:
        return None

    score = _safe_unit_score(candidate.get("score"), default=0.60)
    relevance_score = _safe_unit_score(candidate.get("relevance_score"), default=score)
    raw_id = str(mem_dict.get("id") or "").strip()
    tags = _parse_sidecar_tags(mem_dict.get("tags"))
    project = str(mem_dict.get("project") or "").strip()
    metadata = MemoryMetadata.model_validate({"project": project}) if project else MemoryMetadata()

    mem_kwargs: dict[str, Any] = {
        "partition_id": _AKARI_PARTITION_ID,
        "content": content,
        "tags": tags,
        "metadata": metadata,
        "source": _AKARI_PARTITION_ID,
    }
    if raw_id:
        mem_kwargs["id"] = raw_id

    return MemorySearchResult(
        memory=Memory(**mem_kwargs),
        score=score,
        recency_score=0.0,
        importance_score_normalized=0.5,
        relevance_score=relevance_score,
    )


def _result_to_candidate(result: MemorySearchResult) -> dict[str, Any]:
    """Wrap a ``MemorySearchResult`` for ``merge_federated_candidates`` without lossy serialization."""
    return {
        "score": float(result.score),
        "relevance_score": float(result.relevance_score),
        "memory": {
            "id": result.memory.id,
            "partition_id": result.memory.partition_id,
            "content": result.memory.content,
        },
        "_result": result,
    }


def _search_sidecar_sync(
    query_text: str,
    *,
    settings: Settings,
    limit: int,
    timeout: float,
) -> list[dict[str, Any]]:
    """Resolve knowledge exclusions and query the sidecar synchronously in a worker thread."""
    excluded = excluded_knowledge_projects(settings, cwd=None)
    return search_knowledge_sidecar(
        query_text,
        settings=settings,
        limit=limit,
        exclude_projects=excluded,
        timeout=timeout,
    )


async def _search_sidecar_async(
    query_text: str,
    *,
    settings: Settings,
    limit: int,
    timeout: float,
) -> list[dict[str, Any]]:
    """Run synchronous knowledge-sidecar search off the event loop with graceful fallback."""
    if timeout <= 0 or limit <= 0 or not query_text.strip():
        return []
    try:
        raw = await asyncio.wait_for(
            asyncio.to_thread(
                _search_sidecar_sync,
                query_text,
                settings=settings,
                limit=limit,
                timeout=timeout,
            ),
            timeout=timeout,
        )
        return raw if isinstance(raw, list) else []
    except (asyncio.TimeoutError, TimeoutError):
        logger.debug("Knowledge sidecar search timed out after %.2fs", timeout)
        return []
    except Exception:
        logger.debug("Knowledge sidecar search failed; degrading to Hebb results", exc_info=True)
        return []


def _merge_sidecar_results(
    response: SearchResponse,
    kb_raw: list[dict[str, Any]],
    *,
    top_k: int,
    min_score: float = 0.0,
) -> SearchResponse:
    """Convert sidecar candidates, enforce optional score floor, and merge with Hebb results."""
    kb_results = [
        converted
        for item in kb_raw
        if (converted := _sidecar_candidate_to_result(item)) is not None and converted.score >= min_score
    ]
    if not kb_results:
        return response

    hebb_pool = [_result_to_candidate(r) for r in response.results]
    kb_pool = [_result_to_candidate(r) for r in kb_results]
    merged = merge_federated_candidates(
        hebb_pool,
        kb_pool,
        max_total=top_k,
        per_source_quota=max(1, top_k // 2),
    )
    merged_results = [item["_result"] for item in merged if isinstance(item.get("_result"), MemorySearchResult)]
    return SearchResponse(results=merged_results, related=response.related)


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
    if query.include_knowledge:
        timeout = float(settings.federated_timeout_seconds)
        shares_sidecar = (
            settings.embedding_provider == "knowledge"
            or (settings.rerank_enabled and settings.rerank_provider == "knowledge")
        )
        if shares_sidecar:
            # When Hebb delegates embedding/rerank to the same akari_mem sidecar GPU,
            # run Hebb search first so the sidecar's /deep HTTP timeout budget is not
            # consumed waiting in the sidecar's inference lock behind Hebb's own call.
            response = await searcher.search(query)
            kb_raw = await _search_sidecar_async(
                query.query,
                settings=settings,
                limit=query.top_k,
                timeout=timeout,
            )
        else:
            response, kb_raw = await asyncio.gather(
                searcher.search(query),
                _search_sidecar_async(
                    query.query,
                    settings=settings,
                    limit=query.top_k,
                    timeout=timeout,
                ),
            )
        if kb_raw:
            kb_floor = query.final_min_score if query.strict_recall else max(query.final_min_score, query.min_score)
            response = _merge_sidecar_results(response, kb_raw, top_k=query.top_k, min_score=kb_floor)
    else:
        response = await searcher.search(query)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    write_audit_event(
        "api_search",
        {
            "query": query.query[:200],
            "partition_ids": query.partition_ids,
            "top_k": query.top_k,
            "strict_recall": query.strict_recall,
            "include_knowledge": query.include_knowledge,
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
        hebb_ids = [
            r.memory.id for r in response.results if getattr(r.memory, "partition_id", None) != _AKARI_PARTITION_ID
        ]
        if hebb_ids:
            await store.update_access_batch(hebb_ids)

    return response

"""Health and status endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Request

from hebb import __version__
from hebb.config.settings import Settings
from hebb.embedding.base import EmbeddingProvider
from hebb.embedding.local import NoopEmbedder
from hebb.retrieval.rerank.factory import resolve_rerank_provider
from hebb.scheduler.manager import SchedulerManager
from hebb.server.dependencies import get_embedder, get_scheduler, get_settings

router = APIRouter()


@router.get("/health")
async def health() -> dict[str, Any]:
    return {"status": "ok", "version": __version__}


@router.get("/status")
async def status(
    request: Request,
    scheduler: SchedulerManager = Depends(get_scheduler),
    settings: Settings = Depends(get_settings),
    embedder: EmbeddingProvider = Depends(get_embedder),
) -> dict[str, Any]:
    reranker = getattr(request.app.state, "reranker", None)
    effective_provider = resolve_rerank_provider(settings)
    rerank_provider = getattr(reranker, "provider_name", effective_provider) if reranker is not None else effective_provider
    rerank_model = (
        getattr(reranker, "model_name", settings.rerank_model)
        if reranker is not None
        else ("sidecar" if effective_provider == "knowledge" else settings.rerank_model)
    )
    return {
        "version": __version__,
        "scheduler": scheduler.get_status(),
        "embedding": {
            "enabled": settings.embedding_enabled,
            "provider": settings.embedding_provider,
            "model": settings.embedding_model,
            "dimension": embedder.dimension,
            "available": not isinstance(embedder, NoopEmbedder),
        },
        "rerank": {
            "enabled": settings.rerank_enabled,
            "provider": rerank_provider,
            "model": rerank_model,
            "available": reranker is not None,
        },
    }

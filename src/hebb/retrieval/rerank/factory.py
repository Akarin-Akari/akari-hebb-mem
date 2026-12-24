"""Reranker factory — selects local or knowledge-sidecar provider, ``None`` when disabled."""

from __future__ import annotations

import logging

from hebb.config.settings import Settings
from hebb.retrieval.rerank.base import Reranker
from hebb.retrieval.rerank.knowledge import KnowledgeReranker
from hebb.retrieval.rerank.local import LocalReranker

logger = logging.getLogger(__name__)


def resolve_rerank_provider(settings: Settings) -> str:
    """Resolve effective reranker provider.

    When ``embedding_provider == "knowledge"`` and the user did not explicitly
    pin ``rerank_provider``, default to ``"knowledge"`` so Hebb reuses the
    sidecar's already-loaded MPS/CUDA cross-encoder instead of loading a
    duplicate local model.
    """
    provider = settings.rerank_provider
    if provider == "local" and settings.embedding_provider == "knowledge" and "rerank_provider" not in settings.model_fields_set:
        return "knowledge"
    return provider


def create_reranker(settings: Settings) -> Reranker | None:
    """Build a reranker per settings; return ``None`` when disabled.

    Returning ``None`` (not a no-op) lets the searcher skip the entire
    rerank phase with a single ``is None`` check — keeping the
    rerank-off fast path indistinguishable from the pre-rerank code.
    """
    if not settings.rerank_enabled:
        return None

    provider = resolve_rerank_provider(settings)
    if provider == "knowledge":
        logger.info(
            "Using KnowledgeReranker via sidecar %s (top_n=%d)",
            settings.akari_mem_url,
            settings.rerank_top_n,
        )
        return KnowledgeReranker(settings)

    if provider != "local":
        logger.warning(
            "Unsupported rerank_provider=%r (expected 'local' or 'knowledge'); rerank disabled",
            provider,
        )
        return None

    try:
        return LocalReranker(
            model_name=settings.rerank_model,
            top_n=settings.rerank_top_n,
            hf_endpoint=settings.hf_endpoint,
        )
    except Exception:
        logger.warning(
            "Failed to load reranker %r, rerank disabled",
            settings.rerank_model,
            exc_info=True,
        )
        return None

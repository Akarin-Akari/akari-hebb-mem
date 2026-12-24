"""Knowledge-sidecar reranker backed by the akari_mem HTTP ``/rerank`` endpoint."""

from __future__ import annotations

import asyncio
import logging
import math
from typing import Any

import httpx

from hebb.config.settings import Settings

logger = logging.getLogger(__name__)


class KnowledgeReranker:
    """Cross-encoder reranker that delegates scoring to the akari_mem ``/rerank`` API.

    Reuses the sidecar's already-loaded MPS/CUDA/ONNX cross-encoder (e.g.
    ``BAAI/bge-reranker-v2-m3``) so Hebb Mind avoids loading a duplicate local
    model in a separate Python process.
    """

    def __init__(
        self,
        settings: Settings,
        *,
        timeout: float = 10.0,
    ) -> None:
        """Initialize the knowledge sidecar reranker from settings.

        Args:
            settings: Active Hebb Mind configuration providing ``akari_mem_url``
                and ``rerank_top_n``.
            timeout: Per-request HTTP timeout in seconds for ``POST /rerank``.
        """
        self._rerank_url: str = settings.akari_mem_url.rstrip("/") + "/rerank"
        self._top_n: int = settings.rerank_top_n
        self._timeout: float = timeout
        self._model_name: str = "sidecar"
        self._client: httpx.AsyncClient | None = None
        self._client_loop: asyncio.AbstractEventLoop | None = None

    @property
    def top_n(self) -> int:
        """Maximum candidates to rerank per query."""
        return self._top_n

    @property
    def provider_name(self) -> str:
        """Identifier of this reranker provider."""
        return "knowledge"

    @property
    def model_name(self) -> str:
        """Last reported sidecar reranker model name (or ``'sidecar'`` before first call)."""
        return self._model_name

    def _get_client(self) -> httpx.AsyncClient:
        """Return an ``httpx.AsyncClient`` bound to the active event loop without ambient proxies."""
        loop = asyncio.get_running_loop()
        if self._client is None or self._client.is_closed or self._client_loop is not loop:
            self._client = httpx.AsyncClient(trust_env=False)
            self._client_loop = loop
        return self._client

    def _validate_scores(self, payload: Any, expected_count: int) -> list[float]:
        """Validate ``POST /rerank`` JSON payload and clamp scores into ``[0.0, 1.0]``."""
        if not isinstance(payload, dict):
            raise ValueError(f"Invalid /rerank response: expected dict, got {type(payload).__name__}")
        reported_model = payload.get("model")
        if isinstance(reported_model, str) and reported_model.strip():
            self._model_name = reported_model.strip()

        raw_scores = payload.get("scores")
        if not isinstance(raw_scores, list):
            raise ValueError(f"Invalid /rerank scores: expected list, got {type(raw_scores).__name__}")
        if len(raw_scores) != expected_count:
            raise ValueError(
                f"Rerank score count mismatch: expected {expected_count} scores, got {len(raw_scores)}"
            )

        scores: list[float] = []
        for idx, value in enumerate(raw_scores):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"Invalid non-numeric rerank score at index {idx}")
            fval = float(value)
            if not math.isfinite(fval):
                raise ValueError(f"Non-finite rerank score at index {idx}")
            scores.append(max(0.0, min(1.0, fval)))
        return scores

    async def score(self, query: str, candidates: list[str]) -> list[float]:
        """Score candidate texts against ``query`` via ``POST /rerank``.

        Args:
            query: Search query string.
            candidates: Candidate document texts in input order.

        Returns:
            List of ``[0.0, 1.0]`` relevance probabilities matching ``candidates``.

        Raises:
            httpx.HTTPError: On transport, timeout, or non-2xx HTTP responses.
            ValueError: On malformed payload or score count mismatch.
        """
        if not candidates:
            return []
        client = self._get_client()
        response = await client.post(
            self._rerank_url,
            json={"query": query, "documents": candidates},
            timeout=self._timeout,
        )
        response.raise_for_status()
        return self._validate_scores(response.json(), expected_count=len(candidates))

    async def aclose(self) -> None:
        """Close the underlying async HTTP client if open."""
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
        self._client = None
        self._client_loop = None

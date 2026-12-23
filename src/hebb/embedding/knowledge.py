"""Knowledge-sidecar embedding provider backed by the akari_mem HTTP ``/embed`` endpoint."""

from __future__ import annotations

import asyncio
import logging
import math
from typing import Any

import httpx

from hebb.config.settings import Settings
from hebb.embedding.base import EmbeddingProvider

logger = logging.getLogger(__name__)


def _l2_normalize(vector: list[float]) -> list[float]:
    """Return ``vector`` scaled to unit L2 norm.

    The vector-store cosine conversion (``cosine = 1 - d²/2``) only holds for
    unit vectors, so every provider must return normalized embeddings. A
    zero (or empty) vector is returned unchanged to avoid division by zero.

    Args:
        vector: Validated finite float vector to normalize.

    Returns:
        Unit-norm embedding, or the input unchanged if its norm is zero.

    Raises:
        ValueError: If the Euclidean norm overflows to a non-finite float.
    """
    norm = math.hypot(*vector)
    if norm == 0.0:
        return vector
    if not math.isfinite(norm):
        raise ValueError("Vector L2 norm is non-finite")
    return [v / norm for v in vector]


class KnowledgeEmbedder(EmbeddingProvider):
    """Embedding provider that delegates vectorization to the akari_mem ``/embed`` API.

    Query-path calls (:meth:`embed_query`) use a short timeout and fail open by
    returning ``[]`` so search gracefully degrades to FTS5 keyword retrieval if
    the sidecar is down or misconfigured. Write/batch calls (:meth:`embed` and
    :meth:`embed_batch`) use a longer timeout and surface validation/HTTP errors
    strictly.
    """

    def __init__(
        self,
        settings: Settings,
        *,
        query_timeout: float = 1.0,
        batch_timeout: float = 30.0,
    ) -> None:
        """Initialize the knowledge sidecar embedder from settings.

        Args:
            settings: Global Hebb settings providing ``akari_mem_url``,
                ``embedding_model``, and ``embedding_dim``.
            query_timeout: Timeout in seconds for :meth:`embed_query` requests.
            batch_timeout: Timeout in seconds for :meth:`embed_batch` requests.
        """
        self._embed_url: str = settings.akari_mem_url.rstrip("/") + "/embed"
        self._model: str = settings.embedding_model
        self._dimension: int = settings.embedding_dim
        self._query_timeout: float = query_timeout
        self._batch_timeout: float = batch_timeout
        self._client: httpx.AsyncClient | None = None
        self._client_loop: asyncio.AbstractEventLoop | None = None

    @property
    def dimension(self) -> int:
        """Configured embedding vector dimension."""
        return self._dimension

    def _get_client(self) -> httpx.AsyncClient:
        """Return an ``httpx.AsyncClient`` bound to the currently running event loop.

        Lazily creates a fresh client on first use or whenever the running event
        loop changes (e.g. across sequential ``asyncio.run()`` calls in tests or CLI).
        Uses ``trust_env=False`` so ambient ``HTTP_PROXY``/``ALL_PROXY`` variables
        never intercept loopback calls to the local ``akari_mem`` sidecar.
        """
        loop = asyncio.get_running_loop()
        if self._client is None or self._client.is_closed or self._client_loop is not loop:
            self._client = httpx.AsyncClient(trust_env=False)
            self._client_loop = loop
        return self._client

    def _validate_vectors(self, payload: Any, expected_count: int) -> list[list[float]]:
        """Validate ``/embed`` JSON payload shape, count, dimensions, and L2-normalize.

        Args:
            payload: Parsed JSON body returned by ``POST /embed``.
            expected_count: Expected number of embedding vectors.

        Returns:
            Validated list of unit-L2-normalized float vectors (zero vectors preserved).

        Raises:
            ValueError: If the payload is not a list of finite numeric vectors matching
                ``expected_count`` and :attr:`dimension`, or if vector normalization
                overflows.
        """
        if not isinstance(payload, list):
            raise ValueError(f"Invalid /embed response: expected list of vectors, got {type(payload).__name__}")
        if len(payload) != expected_count:
            raise ValueError(
                f"Embedding count mismatch: expected {expected_count} vectors, got {len(payload)}"
            )

        vectors: list[list[float]] = []
        for idx, raw_vec in enumerate(payload):
            if not isinstance(raw_vec, list):
                raise ValueError(
                    f"Invalid /embed vector at index {idx}: expected list, got {type(raw_vec).__name__}"
                )
            if len(raw_vec) != self.dimension:
                raise ValueError(
                    f"Embedding dimension mismatch at index {idx}: expected {self.dimension}, got {len(raw_vec)}"
                )
            floats: list[float] = []
            for value in raw_vec:
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise ValueError(f"Invalid non-numeric element in vector at index {idx}")
                fval = float(value)
                if not math.isfinite(fval):
                    raise ValueError(f"Non-finite float value in vector at index {idx}")
                floats.append(fval)
            vectors.append(_l2_normalize(floats))
        return vectors

    async def _post_embed(self, texts: list[str], *, timeout: float) -> list[list[float]]:
        """Send texts to ``POST /embed`` and validate the returned vectors.

        Args:
            texts: Non-empty list of input strings.
            timeout: Per-request timeout in seconds.

        Returns:
            List of validated embedding vectors matching ``texts``.

        Raises:
            httpx.HTTPError: On network, timeout, or non-2xx HTTP status errors.
            ValueError: On malformed JSON, count mismatch, or dimension mismatch.
        """
        client = self._get_client()
        response = await client.post(
            self._embed_url,
            json={"model": self._model, "texts": texts},
            timeout=timeout,
        )
        response.raise_for_status()
        payload = response.json()
        return self._validate_vectors(payload, expected_count=len(texts))

    async def embed_query(self, text: str) -> list[float]:
        """Embed a single search query with a short timeout and fail-open fallback.

        Args:
            text: Search query text.

        Returns:
            Embedding vector of length :attr:`dimension`, or ``[]`` on any
            transport, HTTP status, JSON, count, or dimension error.
        """
        try:
            vectors = await self._post_embed([text], timeout=self._query_timeout)
            return vectors[0]
        except Exception as exc:
            logger.warning(
                "KnowledgeEmbedder.embed_query failed (%s): %s; degrading to empty vector",
                type(exc).__name__,
                exc,
            )
            return []

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts via ``POST /embed``.

        Args:
            texts: List of input texts.

        Returns:
            List of float vectors in input order (empty list if ``texts`` is empty).

        Raises:
            httpx.HTTPError: On transport, timeout, or non-2xx HTTP responses.
            ValueError: On malformed JSON, vector count mismatch, or dimension mismatch.
        """
        if not texts:
            return []
        return await self._post_embed(texts, timeout=self._batch_timeout)

    async def embed(self, text: str) -> list[float]:
        """Embed a single text using :meth:`embed_batch`.

        Args:
            text: Input text to embed.

        Returns:
            Embedding vector of length :attr:`dimension`.
        """
        return (await self.embed_batch([text]))[0]

    async def aclose(self) -> None:
        """Close the underlying ``httpx.AsyncClient`` if open on the current loop."""
        client = self._client
        client_loop = self._client_loop
        self._client = None
        self._client_loop = None
        if client is None or client.is_closed:
            return
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None
        if client_loop is None or client_loop is running_loop:
            await client.aclose()

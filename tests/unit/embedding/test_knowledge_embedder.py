"""Unit tests for KnowledgeEmbedder and MemorySearcher FTS5 fallback."""

from __future__ import annotations

import asyncio
import json
import socket
import threading
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import httpx
import pytest

from hebb.config.settings import Settings
from hebb.embedding.factory import create_embedder
from hebb.embedding.knowledge import KnowledgeEmbedder
from hebb.models.memory import MemoryCreate, MemoryQuery
from hebb.retrieval.searcher import MemorySearcher
from hebb.storage.partition_store import SQLitePartitionStore
from hebb.storage.sqlite_store import SQLiteMemoryStore


def _get_unused_port() -> int:
    """Return an ephemeral loopback TCP port that is currently unbound."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@contextmanager
def _mock_embed_server(
    handler: Callable[[str, dict[str, Any]], tuple[int, Any]],
) -> Generator[tuple[str, list[dict[str, Any]]], None, None]:
    """Run a local HTTP server mimicking the akari_mem ``POST /embed`` endpoint."""
    recorded: list[dict[str, Any]] = []

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            payload = json.loads(raw.decode("utf-8"))
            recorded.append({"path": self.path, "body": payload})
            status, response_body = handler(self.path, payload)
            if isinstance(response_body, bytes):
                encoded = response_body
            else:
                encoded = json.dumps(response_body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return None

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}", recorded
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_settings_knowledge_fields_defaults_and_overrides() -> None:
    defaults = Settings()
    assert defaults.akari_mem_url == "http://127.0.0.1:37801"
    assert defaults.akari_mem_db_path is None

    custom = Settings(
        embedding_provider="knowledge",
        akari_mem_url="http://127.0.0.1:41234",
        akari_mem_db_path="/tmp/akari_mem.db",
    )
    assert custom.embedding_provider == "knowledge"
    assert custom.akari_mem_url == "http://127.0.0.1:41234"
    assert custom.akari_mem_db_path == "/tmp/akari_mem.db"


@pytest.mark.asyncio
async def test_factory_creates_knowledge_embedder() -> None:
    settings = Settings(
        embedding_provider="knowledge",
        embedding_model="BAAI/bge-m3",
        embedding_dim=1024,
        akari_mem_url="http://127.0.0.1:49123",
    )
    embedder = await create_embedder(settings)
    try:
        assert isinstance(embedder, KnowledgeEmbedder)
        assert embedder.dimension == 1024
    finally:
        await embedder.aclose()


@pytest.mark.asyncio
async def test_embed_query_returns_empty_when_sidecar_down() -> None:
    unused_port = _get_unused_port()
    settings = Settings(
        embedding_provider="knowledge",
        embedding_model="test/model",
        embedding_dim=4,
        akari_mem_url=f"http://127.0.0.1:{unused_port}",
    )
    embedder = KnowledgeEmbedder(settings)
    try:
        vector = await embedder.embed_query("hello sidecar")
        assert vector == []
    finally:
        await embedder.aclose()


@pytest.mark.asyncio
async def test_embed_query_embed_and_batch_happy_path() -> None:
    def _handle(path: str, payload: dict[str, Any]) -> tuple[int, Any]:
        assert path == "/embed"
        texts = payload["texts"]
        return 200, [[float(idx + 1), 0.25, 0.5, 0.75] for idx, _ in enumerate(texts)]

    with _mock_embed_server(_handle) as (url, recorded):
        settings = Settings(
            embedding_provider="knowledge",
            embedding_model="shared/embed-model",
            embedding_dim=4,
            akari_mem_url=f"{url}/",
        )
        embedder = KnowledgeEmbedder(settings)
        try:
            assert await embedder.embed_batch([]) == []
            assert recorded == []

            q_vec = await embedder.embed_query("query text")
            assert q_vec == [1.0, 0.25, 0.5, 0.75]

            single_vec = await embedder.embed("single text")
            assert single_vec == [1.0, 0.25, 0.5, 0.75]

            batch_vecs = await embedder.embed_batch(["first", "second"])
            assert batch_vecs == [
                [1.0, 0.25, 0.5, 0.75],
                [2.0, 0.25, 0.5, 0.75],
            ]

            assert [entry["path"] for entry in recorded] == ["/embed", "/embed", "/embed"]
            assert recorded[0]["body"] == {"model": "shared/embed-model", "texts": ["query text"]}
            assert recorded[1]["body"] == {"model": "shared/embed-model", "texts": ["single text"]}
            assert recorded[2]["body"] == {"model": "shared/embed-model", "texts": ["first", "second"]}
        finally:
            await embedder.aclose()


@pytest.mark.asyncio
async def test_mismatch_errors_raise_in_batch_and_return_empty_in_query() -> None:
    mode = {"kind": "count"}

    def _handle(_path: str, _payload: dict[str, Any]) -> tuple[int, Any]:
        if mode["kind"] == "count":
            return 200, [[0.1, 0.2, 0.3, 0.4]]  # 1 vector for 2 inputs (or wrong count)
        if mode["kind"] == "count_empty":
            return 200, []
        if mode["kind"] == "dim":
            return 200, [[0.1, 0.2]]  # dim 2 != 4
        return 200, b"{not-valid-json"

    with _mock_embed_server(_handle) as (url, _recorded):
        settings = Settings(
            embedding_provider="knowledge",
            embedding_model="m",
            embedding_dim=4,
            akari_mem_url=url,
        )
        embedder = KnowledgeEmbedder(settings)
        try:
            mode["kind"] = "count"
            with pytest.raises(ValueError, match="count|expected|vectors"):
                await embedder.embed_batch(["a", "b"])

            mode["kind"] = "count_empty"
            assert await embedder.embed_query("a") == []

            mode["kind"] = "dim"
            with pytest.raises(ValueError, match="dimension"):
                await embedder.embed_batch(["a"])
            assert await embedder.embed_query("a") == []

            mode["kind"] = "bad_json"
            assert await embedder.embed_query("a") == []
            with pytest.raises(ValueError):
                await embedder.embed_batch(["a"])
        finally:
            await embedder.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", [409, 500])
async def test_http_error_statuses_handled(status_code: int) -> None:
    def _handle(_path: str, _payload: dict[str, Any]) -> tuple[int, Any]:
        return status_code, {"error": f"status {status_code}"}

    with _mock_embed_server(_handle) as (url, _recorded):
        settings = Settings(
            embedding_provider="knowledge",
            embedding_model="wrong/model",
            embedding_dim=4,
            akari_mem_url=url,
        )
        embedder = KnowledgeEmbedder(settings)
        try:
            assert await embedder.embed_query("hello") == []
            with pytest.raises(httpx.HTTPStatusError):
                await embedder.embed_batch(["hello"])
        finally:
            await embedder.aclose()


@pytest.mark.asyncio
async def test_embed_query_times_out_quickly_and_returns_empty() -> None:
    release = threading.Event()

    def _handle(_path: str, _payload: dict[str, Any]) -> tuple[int, Any]:
        release.wait(timeout=3.0)
        return 200, [[0.1, 0.2, 0.3, 0.4]]

    with _mock_embed_server(_handle) as (url, _recorded):
        settings = Settings(
            embedding_provider="knowledge",
            embedding_model="slow/model",
            embedding_dim=4,
            akari_mem_url=url,
        )
        embedder = KnowledgeEmbedder(settings)
        try:
            started = time.monotonic()
            vec = await embedder.embed_query("slow query")
            elapsed = time.monotonic() - started
            assert vec == []
            assert elapsed < 2.5
        finally:
            release.set()
            await embedder.aclose()


def test_aclose_and_safe_lifecycle_across_asyncio_run_calls() -> None:
    def _handle(_path: str, payload: dict[str, Any]) -> tuple[int, Any]:
        return 200, [[0.5, 0.5, 0.5, 0.5] for _ in payload["texts"]]

    with _mock_embed_server(_handle) as (url, _recorded):
        settings = Settings(
            embedding_provider="knowledge",
            embedding_model="loop/model",
            embedding_dim=4,
            akari_mem_url=url,
        )
        # Instantiated outside any running event loop.
        embedder = KnowledgeEmbedder(settings)

        first = asyncio.run(embedder.embed_query("first loop"))
        second = asyncio.run(embedder.embed_query("second loop"))
        assert first == [0.5, 0.5, 0.5, 0.5]
        assert second == [0.5, 0.5, 0.5, 0.5]

        # Idempotent aclose across loops.
        asyncio.run(embedder.aclose())
        asyncio.run(embedder.aclose())


@pytest.mark.asyncio
async def test_searcher_query_vector_prefers_embed_query_and_falls_back_to_embed(
    memory_store: SQLiteMemoryStore,
) -> None:
    class _DualEmbedder:
        dimension = 4

        def __init__(self) -> None:
            self.calls: list[str] = []

        async def embed_query(self, text: str) -> list[float]:
            self.calls.append(f"embed_query:{text}")
            return [0.1, 0.2, 0.3, 0.4]

        async def embed(self, text: str) -> list[float]:
            self.calls.append(f"embed:{text}")
            return [0.9, 0.9, 0.9, 0.9]

        async def embed_batch(self, texts: list[str]) -> list[list[float]]:
            return [[0.9, 0.9, 0.9, 0.9] for _ in texts]

        async def aclose(self) -> None:
            return None

    class _LegacyEmbedder:
        dimension = 4

        def __init__(self) -> None:
            self.calls: list[str] = []

        async def embed(self, text: str) -> list[float]:
            self.calls.append(f"embed:{text}")
            return [0.2, 0.4, 0.6, 0.8]

        async def embed_batch(self, texts: list[str]) -> list[list[float]]:
            return [[0.2, 0.4, 0.6, 0.8] for _ in texts]

        async def aclose(self) -> None:
            return None

    dual = _DualEmbedder()
    searcher_dual = MemorySearcher(store=memory_store, embedder=dual)
    assert await searcher_dual._query_vector("hello") == [0.1, 0.2, 0.3, 0.4]
    assert dual.calls == ["embed_query:hello"]

    legacy = _LegacyEmbedder()
    searcher_legacy = MemorySearcher(store=memory_store, embedder=legacy)
    assert await searcher_legacy._query_vector("hello") == [0.2, 0.4, 0.6, 0.8]
    assert legacy.calls == ["embed:hello"]


@pytest.mark.asyncio
async def test_searcher_gracefully_falls_back_to_fts5_when_embed_query_returns_empty(
    memory_store: SQLiteMemoryStore,
    partition_store: SQLitePartitionStore,
) -> None:
    _ = partition_store
    created = await memory_store.create(
        MemoryCreate(
            content="Quantum nebula calibration notes for akari knowledge sidecar",
            partition_id="mem_semantic",
            tags=["quantum", "nebula"],
        ),
        embedding=None,
    )

    unused_port = _get_unused_port()
    embedder = KnowledgeEmbedder(
        Settings(
            embedding_provider="knowledge",
            embedding_model="m",
            embedding_dim=384,
            akari_mem_url=f"http://127.0.0.1:{unused_port}",
        )
    )
    try:
        searcher = MemorySearcher(store=memory_store, embedder=embedder)
        response = await searcher.search(MemoryQuery(query="quantum nebula calibration", top_k=5))
        assert [hit.memory.id for hit in response.results] == [created.id]
    finally:
        await embedder.aclose()

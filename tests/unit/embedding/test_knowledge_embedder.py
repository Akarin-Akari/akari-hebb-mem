"""Unit tests for KnowledgeEmbedder and MemorySearcher FTS5 fallback."""

from __future__ import annotations

import asyncio
import json
import math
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
from hebb.models.memory import MemoryCreate, MemoryMetadata, MemoryQuery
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

    expected_first = [v / math.hypot(1.0, 0.25, 0.5, 0.75) for v in (1.0, 0.25, 0.5, 0.75)]
    expected_second = [v / math.hypot(2.0, 0.25, 0.5, 0.75) for v in (2.0, 0.25, 0.5, 0.75)]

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
            assert q_vec == pytest.approx(expected_first)
            assert math.hypot(*q_vec) == pytest.approx(1.0)

            single_vec = await embedder.embed("single text")
            assert single_vec == pytest.approx(expected_first)
            assert math.hypot(*single_vec) == pytest.approx(1.0)

            batch_vecs = await embedder.embed_batch(["first", "second"])
            assert len(batch_vecs) == 2
            assert batch_vecs[0] == pytest.approx(expected_first)
            assert batch_vecs[1] == pytest.approx(expected_second)
            assert math.hypot(*batch_vecs[0]) == pytest.approx(1.0)
            assert math.hypot(*batch_vecs[1]) == pytest.approx(1.0)

            assert [entry["path"] for entry in recorded] == ["/embed", "/embed", "/embed"]
            assert recorded[0]["body"] == {"model": "shared/embed-model", "texts": ["query text"]}
            assert recorded[1]["body"] == {"model": "shared/embed-model", "texts": ["single text"]}
            assert recorded[2]["body"] == {"model": "shared/embed-model", "texts": ["first", "second"]}
        finally:
            await embedder.aclose()


@pytest.mark.asyncio
async def test_l2_normalization_and_zero_vector_preservation() -> None:
    responses: dict[str, Any] = {
        "scaled": [[3.0, 4.0, 0.0, 0.0]],
        "ints": [[3, 4, 0, 0]],
        "zero": [[0.0, 0.0, 0.0, 0.0]],
        "large_finite": [[1e308, 1e308, 0.0, 0.0]],
        "overflow": [[1.5e308, 1.5e308, 0.0, 0.0]],
    }
    mode = {"kind": "scaled"}

    def _handle(_path: str, _payload: dict[str, Any]) -> tuple[int, Any]:
        return 200, responses[mode["kind"]]

    with _mock_embed_server(_handle) as (url, _recorded):
        settings = Settings(
            embedding_provider="knowledge",
            embedding_model="norm/model",
            embedding_dim=4,
            akari_mem_url=url,
        )
        embedder = KnowledgeEmbedder(settings)
        try:
            mode["kind"] = "scaled"
            assert await embedder.embed_query("q") == pytest.approx([0.6, 0.8, 0.0, 0.0])
            assert await embedder.embed("w") == pytest.approx([0.6, 0.8, 0.0, 0.0])

            mode["kind"] = "ints"
            vec = await embedder.embed("ints")
            assert all(isinstance(v, float) for v in vec)
            assert vec == pytest.approx([0.6, 0.8, 0.0, 0.0])

            mode["kind"] = "zero"
            assert await embedder.embed_query("zero") == [0.0, 0.0, 0.0, 0.0]
            assert await embedder.embed("zero") == [0.0, 0.0, 0.0, 0.0]

            mode["kind"] = "large_finite"
            inv_sqrt2 = 1.0 / math.sqrt(2.0)
            assert await embedder.embed("large") == pytest.approx([inv_sqrt2, inv_sqrt2, 0.0, 0.0])

            mode["kind"] = "overflow"
            assert await embedder.embed_query("huge") == []
            with pytest.raises(ValueError, match="non-finite"):
                await embedder.embed_batch(["huge"])
        finally:
            await embedder.aclose()


@pytest.mark.asyncio
async def test_loopback_bypasses_ambient_proxy_env_vars(monkeypatch: pytest.MonkeyPatch) -> None:
    dead_proxy_port = _get_unused_port()
    dead_proxy = f"http://127.0.0.1:{dead_proxy_port}"
    monkeypatch.setenv("HTTP_PROXY", dead_proxy)
    monkeypatch.setenv("http_proxy", dead_proxy)
    monkeypatch.setenv("ALL_PROXY", dead_proxy)
    monkeypatch.setenv("all_proxy", dead_proxy)

    def _handle(_path: str, payload: dict[str, Any]) -> tuple[int, Any]:
        return 200, [[3.0, 4.0, 0.0, 0.0] for _ in payload["texts"]]

    with _mock_embed_server(_handle) as (url, _recorded):
        settings = Settings(
            embedding_provider="knowledge",
            embedding_model="proxy/model",
            embedding_dim=4,
            akari_mem_url=url,
        )
        embedder = KnowledgeEmbedder(settings)
        try:
            assert await embedder.embed_query("q") == pytest.approx([0.6, 0.8, 0.0, 0.0])
            assert await embedder.embed("w") == pytest.approx([0.6, 0.8, 0.0, 0.0])
            assert await embedder.embed_batch(["a", "b"]) == [
                pytest.approx([0.6, 0.8, 0.0, 0.0]),
                pytest.approx([0.6, 0.8, 0.0, 0.0]),
            ]
        finally:
            await embedder.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("raw_payload", "expected_pattern"),
    [
        pytest.param({"vectors": [[1.0, 0.0, 0.0, 0.0]]}, "expected list of vectors", id="top-level-dict"),
        pytest.param("not-a-list", "expected list of vectors", id="top-level-str"),
        pytest.param(123, "expected list of vectors", id="top-level-int"),
        pytest.param(["not-a-vector"], "expected list", id="item-str"),
        pytest.param([123], "expected list", id="item-int"),
        pytest.param([[True, 0.0, 0.0, 0.0]], "non-numeric", id="bool-true"),
        pytest.param([[0.0, False, 0.0, 0.0]], "non-numeric", id="bool-false"),
        pytest.param([["1.0", 0.0, 0.0, 0.0]], "non-numeric", id="str-element"),
        pytest.param([[None, 0.0, 0.0, 0.0]], "non-numeric", id="none-element"),
        pytest.param(b"[[NaN, 0.0, 0.0, 0.0]]", "Non-finite", id="nan-element"),
        pytest.param(b"[[Infinity, 0.0, 0.0, 0.0]]", "Non-finite", id="pos-inf-element"),
        pytest.param(b"[[-Infinity, 0.0, 0.0, 0.0]]", "Non-finite", id="neg-inf-element"),
    ],
)
async def test_validate_vectors_rejects_malformed_payloads(
    raw_payload: Any,
    expected_pattern: str,
) -> None:
    def _handle(_path: str, _payload: dict[str, Any]) -> tuple[int, Any]:
        return 200, raw_payload

    with _mock_embed_server(_handle) as (url, _recorded):
        settings = Settings(
            embedding_provider="knowledge",
            embedding_model="validate/model",
            embedding_dim=4,
            akari_mem_url=url,
        )
        embedder = KnowledgeEmbedder(settings)
        try:
            with pytest.raises(ValueError, match=expected_pattern):
                await embedder.embed_batch(["a"])
            assert await embedder.embed_query("a") == []
        finally:
            await embedder.aclose()


@pytest.mark.asyncio
async def test_write_path_raises_connect_error_when_sidecar_down() -> None:
    unused_port = _get_unused_port()
    settings = Settings(
        embedding_provider="knowledge",
        embedding_model="test/model",
        embedding_dim=4,
        akari_mem_url=f"http://127.0.0.1:{unused_port}",
    )
    embedder = KnowledgeEmbedder(settings)
    try:
        with pytest.raises(httpx.ConnectError):
            await embedder.embed("write single")
        with pytest.raises(httpx.ConnectError):
            await embedder.embed_batch(["write batch"])
    finally:
        await embedder.aclose()


@pytest.mark.asyncio
async def test_write_path_raises_timeout_on_batch_timeout_expiry() -> None:
    release = threading.Event()

    def _handle(_path: str, _payload: dict[str, Any]) -> tuple[int, Any]:
        release.wait(timeout=3.0)
        return 200, [[0.5, 0.5, 0.5, 0.5]]

    with _mock_embed_server(_handle) as (url, _recorded):
        settings = Settings(
            embedding_provider="knowledge",
            embedding_model="slow/model",
            embedding_dim=4,
            akari_mem_url=url,
        )
        embedder = KnowledgeEmbedder(settings, batch_timeout=0.1)
        try:
            with pytest.raises(httpx.TimeoutException):
                await embedder.embed("slow single")
            with pytest.raises(httpx.TimeoutException):
                await embedder.embed_batch(["slow batch"])
        finally:
            release.set()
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
async def test_same_loop_aclose_closes_client_and_recreates_on_next_call() -> None:
    def _handle(_path: str, payload: dict[str, Any]) -> tuple[int, Any]:
        return 200, [[0.5, 0.5, 0.5, 0.5] for _ in payload["texts"]]

    with _mock_embed_server(_handle) as (url, _recorded):
        settings = Settings(
            embedding_provider="knowledge",
            embedding_model="loop/model",
            embedding_dim=4,
            akari_mem_url=url,
        )
        embedder = KnowledgeEmbedder(settings)

        first = await embedder.embed_query("before close")
        assert first == pytest.approx([0.5, 0.5, 0.5, 0.5])
        first_client = embedder._client
        assert first_client is not None
        assert not first_client.is_closed

        await embedder.aclose()
        assert first_client.is_closed
        assert embedder._client is None

        # Second aclose on same loop is a safe no-op.
        await embedder.aclose()

        # Subsequent call lazily recreates a fresh AsyncClient.
        second = await embedder.embed_query("after close")
        assert second == pytest.approx([0.5, 0.5, 0.5, 0.5])
        second_client = embedder._client
        assert second_client is not None
        assert second_client is not first_client
        assert not second_client.is_closed

        await embedder.aclose()
        assert second_client.is_closed
        assert embedder._client is None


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


@pytest.mark.asyncio
async def test_searcher_scoped_groups_path_falls_back_to_fts5_when_embed_query_returns_empty(
    memory_store: SQLiteMemoryStore,
    partition_store: SQLitePartitionStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _ = partition_store
    semantic_mem = await memory_store.create(
        MemoryCreate(
            content="pytest sqlite calibration notes for general troubleshooting",
            partition_id="mem_semantic",
            tags=["pytest", "sqlite"],
        ),
        embedding=None,
    )
    alpha_mem = await memory_store.create(
        MemoryCreate(
            content="pytest sqlite calibration failure fixed in proj-alpha",
            partition_id="mem_engineering",
            source="engineering",
            metadata=MemoryMetadata(engineering_project="proj-alpha"),
        ),
        embedding=None,
    )
    beta_mem = await memory_store.create(
        MemoryCreate(
            content="pytest sqlite calibration failure fixed in proj-beta",
            partition_id="mem_engineering",
            source="engineering",
            metadata=MemoryMetadata(engineering_project="proj-beta"),
        ),
        embedding=None,
    )

    vector_calls = 0
    original_search_by_vector = memory_store.search_by_vector

    async def _spy_search_by_vector(*args: Any, **kwargs: Any) -> list[Any]:
        nonlocal vector_calls
        vector_calls += 1
        return await original_search_by_vector(*args, **kwargs)

    monkeypatch.setattr(memory_store, "search_by_vector", _spy_search_by_vector)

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
        # "debug pytest" triggers non-zero engineering recall_budget so `groups` is active.
        response = await searcher.search(
            MemoryQuery(
                query="debug pytest sqlite calibration",
                top_k=5,
                engineering_project="proj-alpha",
            )
        )
        hit_ids = {hit.memory.id for hit in response.results}
        assert semantic_mem.id in hit_ids
        assert alpha_mem.id in hit_ids
        assert beta_mem.id not in hit_ids
        assert vector_calls == 0
    finally:
        await embedder.aclose()


@pytest.mark.asyncio
async def test_searcher_scoped_groups_path_prefers_embed_query(
    memory_store: SQLiteMemoryStore,
    partition_store: SQLitePartitionStore,
) -> None:
    _ = partition_store

    class _TrackingEmbedder:
        dimension = 384

        def __init__(self) -> None:
            self.calls: list[str] = []

        async def embed_query(self, text: str) -> list[float]:
            self.calls.append(f"embed_query:{text}")
            return []

        async def embed(self, text: str) -> list[float]:
            self.calls.append(f"embed:{text}")
            return [0.0] * 384

        async def embed_batch(self, texts: list[str]) -> list[list[float]]:
            return [[0.0] * 384 for _ in texts]

        async def aclose(self) -> None:
            return None

    await memory_store.create(
        MemoryCreate(
            content="pytest traceback evidence in proj-gamma",
            partition_id="mem_engineering",
            source="engineering",
            metadata=MemoryMetadata(engineering_project="proj-gamma"),
        ),
        embedding=None,
    )

    embedder = _TrackingEmbedder()
    searcher = MemorySearcher(store=memory_store, embedder=embedder)
    response = await searcher.search(
        MemoryQuery(
            query="debug pytest traceback",
            top_k=5,
            engineering_project="proj-gamma",
        )
    )
    assert len(response.results) == 1
    assert embedder.calls == ["embed_query:debug pytest traceback"]


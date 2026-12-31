"""Hardening tests for akari_mem.store and akari_mem.api_server."""

from __future__ import annotations

import http.client
import json
import sqlite3
import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

import akari_mem.api_server as api_server
from akari_mem.embeddings import EmbeddingProvider
from akari_mem.store import MemoryStore


class FakeEmbeddingProvider(EmbeddingProvider):
    """Deterministic lightweight embedding provider for unit/integration tests."""

    def __init__(self, model_name: str = "test/fake-embed-v1") -> None:
        self._model_name = model_name
        self.fail_embed = False
        self.loaded = True
        self.unload_calls = 0

    @property
    def dimension(self) -> int:
        return 4

    @property
    def model_name(self) -> str:
        return self._model_name

    def is_loaded(self) -> bool:
        return self.loaded

    def unload(self) -> None:
        self.loaded = False
        self.unload_calls += 1

    def embed(self, texts: list[str]) -> list[list[float]]:
        if self.fail_embed:
            raise RuntimeError("embedding provider unavailable")
        self.loaded = True
        vectors: list[list[float]] = []
        for text in texts:
            low = text.lower()
            v = [
                1.0 + low.count("alpha") + low.count("vector") + low.count("quantum"),
                1.0 + low.count("beta") + low.count("tag") + low.count("foo"),
                1.0 + low.count("gamma") + low.count("sqlite") + low.count("outbox"),
                1.0 + (len(low) % 7) * 0.1,
            ]
            norm = sum(x * x for x in v) ** 0.5
            vectors.append([x / norm for x in v])
        return vectors


class FailingReranker:
    """Reranker stub that fails to verify graceful RRF fallback."""

    model_name = "test/failing-reranker"

    def _resolve_device(self) -> str:
        return "cpu"

    def rerank(self, query: str, documents: list[dict[str, Any]], top_k: int = 5) -> list[dict[str, Any]]:
        raise RuntimeError("reranker exploded")


class DeviceSpyReranker:
    """Reranker stub that records candidate pool size for a given device."""

    model_name = "test/spy-reranker"

    def __init__(self, device: str) -> None:
        self._device = device
        self.seen_counts: list[int] = []

    def _resolve_device(self) -> str:
        return self._device

    def rerank(self, query: str, documents: list[dict[str, Any]], top_k: int = 5) -> list[dict[str, Any]]:
        self.seen_counts.append(len(documents))
        return documents[:top_k]


def _start_test_server(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    provider: FakeEmbeddingProvider | None = None,
) -> tuple[ThreadingHTTPServer, threading.Thread, MemoryStore, FakeEmbeddingProvider, int]:
    """Spin up an isolated ThreadingHTTPServer bound to an arbitrary loopback port."""
    emb = provider or FakeEmbeddingProvider()
    store = MemoryStore(data_dir=str(tmp_path), embedding_provider=emb, reranker=None)
    monkeypatch.setattr(api_server, "DATA_DIR", str(tmp_path))
    monkeypatch.setattr(api_server, "DB_PATH", store.db_path)
    monkeypatch.setattr(api_server, "_store", store)
    monkeypatch.setattr(api_server, "_warmup_state", "ready")

    server = ThreadingHTTPServer(("127.0.0.1", 0), api_server.AkariMemHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, store, emb, port


def _http_request(
    port: int,
    method: str,
    path: str,
    *,
    body: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], Any]:
    """Send a raw HTTP request with customizable Host/Origin headers."""
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        req_headers: dict[str, str] = {}
        payload: bytes | None = None
        if body is not None:
            payload = json.dumps(body).encode("utf-8")
            req_headers["Content-Type"] = "application/json"
        if headers:
            req_headers.update(headers)
        skip_host = any(k.lower() == "host" for k in req_headers)
        conn.putrequest(method, path, skip_host=skip_host)
        for k, v in req_headers.items():
            conn.putheader(k, v)
        if payload is not None:
            conn.putheader("Content-Length", str(len(payload)))
        conn.endheaders(payload)
        resp = conn.getresponse()
        raw = resp.read()
        resp_headers = {k.lower(): v for k, v in resp.getheaders()}
        try:
            parsed = json.loads(raw.decode("utf-8")) if raw else None
        except Exception:
            parsed = raw.decode("utf-8", errors="replace")
        return resp.status, resp_headers, parsed
    finally:
        conn.close()


def test_pending_outbox_persists_and_flushes_to_chroma(tmp_path: Path) -> None:
    emb = FakeEmbeddingProvider()
    store = MemoryStore(data_dir=str(tmp_path), embedding_provider=emb)

    # Save to SQLite only: pending outbox should record revision=1 and Chroma stays empty.
    id1 = store.save_sqlite_only("Outbox Alpha", "SQLite outbox persistence alpha", tags="outbox", project="p1")
    id2 = store.save_sqlite_only("Outbox Beta", "SQLite outbox persistence beta", tags="outbox", project="p1")
    id3 = store.save_sqlite_only("Outbox Gamma", "SQLite outbox persistence gamma", tags="outbox", project="p1")

    assert store._collection.count() == 0

    conn = sqlite3.connect(store.db_path)
    rows = conn.execute("SELECT id, revision FROM pending ORDER BY id").fetchall()
    assert rows == [(id1, 1), (id2, 1), (id3, 1)]

    # Updating a row in SQLite must bump its integer revision via UPDATE trigger.
    conn.execute("UPDATE memories SET title = ? WHERE id = ?", ("Outbox Alpha v2", id1))
    conn.commit()
    rev_after_update = conn.execute("SELECT revision FROM pending WHERE id = ?", (id1,)).fetchone()[0]
    assert isinstance(rev_after_update, int)
    assert rev_after_update == 2
    conn.close()

    # Conditional revision check: simulate concurrent update during flush_index().
    original_add = store._collection.add
    bumped_once = {"done": False}

    def add_with_concurrent_update(*args: Any, **kwargs: Any) -> Any:
        result = original_add(*args, **kwargs)
        if not bumped_once["done"]:
            bumped_once["done"] = True
            c2 = sqlite3.connect(store.db_path)
            c2.execute("UPDATE memories SET title = ? WHERE id = ?", ("Outbox Alpha v3", id1))
            c2.commit()
            c2.close()
        return result

    store._collection.add = add_with_concurrent_update  # type: ignore[method-assign]
    flushed = store.flush_index(batch_size=2)
    store._collection.add = original_add  # type: ignore[method-assign]

    assert flushed >= 3
    assert store._collection.count() == 3

    conn = sqlite3.connect(store.db_path)
    remaining = conn.execute("SELECT id, revision FROM pending").fetchall()
    assert remaining == []

    # Verify latest version (v3) made it to Chroma, not stale v2.
    chroma_doc = store._collection.get(ids=[f"mem_{id1}"])
    assert chroma_doc["documents"] and "Outbox Alpha v3" in chroma_doc["documents"][0]

    # Deleting in SQLite must enqueue a tombstone via DELETE trigger and flush deletes Chroma.
    conn.execute("DELETE FROM memories WHERE id = ?", (id2,))
    conn.commit()
    tombstone = conn.execute("SELECT id, revision FROM pending WHERE id = ?", (id2,)).fetchall()
    assert len(tombstone) == 1
    conn.close()

    flushed_del = store.flush_index(batch_size=2)
    assert flushed_del == 1
    assert store._collection.count() == 2
    assert store._collection.get(ids=[f"mem_{id2}"])["ids"] == []


def test_tags_filter_exact_case_insensitive_and_no_cross_project_leak(tmp_path: Path) -> None:
    emb = FakeEmbeddingProvider()
    store = MemoryStore(data_dir=str(tmp_path), embedding_provider=emb)

    m_exact = store.save("Exact Tag", "quantum vector alpha payload", tags="foo_bar,MixedCase_Tag", project="proj_a")
    m_like_trap = store.save("Like Trap", "quantum vector alpha payload", tags="fooXbar", project="proj_a")
    m_other_proj = store.save("Other Project", "quantum vector alpha payload", tags="foo_bar", project="proj_b")

    # 1) Underscore in tags must NOT behave as SQL LIKE single-char wildcard.
    res_under = store.deep_search("quantum vector alpha", limit=10, tags="foo_bar", project="proj_a")
    assert [r["id"] for r in res_under] == [m_exact]
    assert m_like_trap not in [r["id"] for r in res_under]

    # 2) Case-insensitive match via instr(lower(tags), lower(?)) > 0.
    res_ci = store.deep_search("quantum vector alpha", limit=10, tags="mixedcase_tag", project="proj_a")
    assert [r["id"] for r in res_ci] == [m_exact]

    # 3) Non-matching tag in proj_a must return empty — NEVER leak proj_b or fall back unfiltered.
    res_none = store.deep_search("quantum vector alpha", limit=10, tags="no_such_tag", project="proj_a")
    assert res_none == []

    # 4) projects and exclude_projects filtering.
    res_only_a = store.deep_search("quantum vector alpha", limit=10, projects=["proj_a"])
    assert {r["id"] for r in res_only_a} == {m_exact, m_like_trap}
    assert m_other_proj not in {r["id"] for r in res_only_a}

    res_excl_b = store.deep_search("quantum vector alpha", limit=10, exclude_projects=["proj_b"])
    assert {r["id"] for r in res_excl_b} == {m_exact, m_like_trap}

    # 5) Stale pending item must be excluded from vector hits when project/tags changed in SQLite.
    conn = sqlite3.connect(store.db_path)
    conn.execute("UPDATE memories SET project = ?, tags = ? WHERE id = ?", ("proj_b", "changed", m_exact))
    conn.commit()
    conn.close()
    res_after_stale = store.deep_search("quantum vector alpha", limit=10, project="proj_a", tags="foo_bar")
    assert m_exact not in [r["id"] for r in res_after_stale]


def test_deep_search_reranker_fallback_and_adaptive_fetch_k(tmp_path: Path) -> None:
    emb = FakeEmbeddingProvider()
    store = MemoryStore(data_dir=str(tmp_path / "rrf"), embedding_provider=emb, reranker=FailingReranker())
    mid = store.save("RRF Fallback", "quantum vector alpha rerank failure test", tags="rrf", project="p1")

    results = store.deep_search("quantum vector alpha", limit=5)
    assert [r["id"] for r in results] == [mid]
    assert "rrf_score" in results[0]

    # Verify MPS/CUDA adaptive fetch_k (max(limit*5, 25)) vs CPU (max(limit*3, 15)) is preserved.
    mps_spy = DeviceSpyReranker("mps")
    cpu_spy = DeviceSpyReranker("cpu")
    store_mps = MemoryStore(data_dir=str(tmp_path / "mps"), embedding_provider=emb, reranker=mps_spy)
    store_cpu = MemoryStore(data_dir=str(tmp_path / "cpu"), embedding_provider=emb, reranker=cpu_spy)
    for i in range(30):
        store_mps.save(f"Doc {i}", f"quantum alpha item {i}", project="p1")
        store_cpu.save(f"Doc {i}", f"quantum alpha item {i}", project="p1")

    store_mps.deep_search("quantum alpha", limit=5)
    store_cpu.deep_search("quantum alpha", limit=5)
    assert mps_spy.seen_counts[-1] >= 25
    assert cpu_spy.seen_counts[-1] <= 20


def test_delete_rolls_back_and_reraises_on_fts5_error(tmp_path: Path) -> None:
    emb = FakeEmbeddingProvider()
    store = MemoryStore(data_dir=str(tmp_path), embedding_provider=emb)
    mid = store.save("Keep Me", "important content that must not be orphaned", project="p1")

    def boom(*args: Any, **kwargs: Any) -> None:
        raise sqlite3.OperationalError("simulated FTS5 corruption")

    store._fts_delete = boom  # type: ignore[method-assign]
    with pytest.raises(sqlite3.OperationalError, match="simulated FTS5 corruption"):
        store.delete(mid)

    # Row must still exist in SQLite because transaction rolled back.
    assert store.get(mid) is not None


def test_reader_query_only_and_multithreaded_reads(tmp_path: Path) -> None:
    emb = FakeEmbeddingProvider()
    store = MemoryStore(data_dir=str(tmp_path), embedding_provider=emb)
    mid = store.save("Concurrent Read", "multi-threaded reader verification", project="p1")

    # _reader() must enforce PRAGMA query_only=ON.
    with pytest.raises(sqlite3.OperationalError):
        store._reader().execute("DELETE FROM memories WHERE id = ?", (mid,))

    def read_in_worker(_: int) -> tuple[int, int]:
        conn = store._reader()
        row = conn.execute("SELECT id FROM memories WHERE id = ?", (mid,)).fetchone()
        return id(conn), int(row["id"])

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(read_in_worker, range(8)))

    assert all(found_id == mid for _, found_id in results)


def test_deep_search_returns_degraded_headers_when_vector_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    server, thread, store, emb, port = _start_test_server(monkeypatch, tmp_path)
    try:
        mid = store.save("Vector Resilience", "quantum fallback test document", tags="resilience", project="core")

        # 1) POST /embed works with matching active model.
        status, _, body = _http_request(
            port,
            "POST",
            "/embed",
            body={"model": emb.model_name, "texts": ["quantum fallback"]},
        )
        assert status == 200
        assert isinstance(body, list)
        assert len(body) == 1
        assert len(body[0]) == emb.dimension

        # 2) Normal hybrid /deep sets X-AHM-Search-Mode: hybrid and no degraded header.
        status, headers, results = _http_request(port, "GET", "/deep?q=quantum&limit=5")
        assert status == 200
        assert headers.get("x-ahm-search-mode") == "hybrid"
        assert "x-ahm-degraded" not in headers
        assert [r["id"] for r in results] == [mid]

        # 3) When vector fails, /deep falls back to FTS with degraded headers.
        emb.fail_embed = True
        status, headers, results = _http_request(port, "GET", "/deep?q=quantum&limit=5")
        assert status == 200
        assert headers.get("x-ahm-search-mode") == "fts-fallback"
        assert headers.get("x-ahm-degraded") == "vector-unavailable"
        assert [r["id"] for r in results] == [mid]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_embed_returns_409_on_model_mismatch(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    server, thread, _store, _emb, port = _start_test_server(monkeypatch, tmp_path)
    try:
        status, _, body = _http_request(
            port,
            "POST",
            "/embed",
            body={"model": "other/wrong-model", "texts": ["hello"]},
        )
        assert status == 409
        assert "error" in body

        # Invalid body shape returns 400.
        status_bad, _, _ = _http_request(port, "POST", "/embed", body={"model": 123, "texts": "not-a-list"})
        assert status_bad == 400
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_deep_endpoint_exclude_projects(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    server, thread, store, emb, port = _start_test_server(monkeypatch, tmp_path)
    try:
        id_a = store.save("Alpha Doc", "shared keyword nebula", project="alpha")
        id_b = store.save("Beta Doc", "shared keyword nebula", project="beta")
        id_g = store.save("Gamma Doc", "shared keyword nebula", project="gamma")

        # Comma-separated exclude_projects in normal hybrid mode.
        status, headers, results = _http_request(port, "GET", "/deep?q=nebula&limit=10&exclude_projects=beta")
        assert status == 200
        assert headers.get("x-ahm-search-mode") == "hybrid"
        assert {r["id"] for r in results} == {id_a, id_g}
        assert id_b not in {r["id"] for r in results}

        # JSON array exclude_projects in degraded FTS fallback mode.
        emb.fail_embed = True
        qs = urllib.parse.urlencode({"q": "nebula", "limit": 10, "exclude_projects": json.dumps(["beta", "gamma"])})
        status, headers, results = _http_request(port, "GET", f"/deep?{qs}")
        assert status == 200
        assert headers.get("x-ahm-search-mode") == "fts-fallback"
        assert [r["id"] for r in results] == [id_a]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_loopback_host_and_origin_check_with_arbitrary_port(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    server, thread, _store, _emb, port = _start_test_server(monkeypatch, tmp_path)
    try:
        assert port != 37801  # Ephemeral arbitrary port

        # Arbitrary loopback ports must be allowed for 127.0.0.1, localhost, and [::1].
        for valid_host in (f"127.0.0.1:{port}", f"localhost:{port}", f"[::1]:{port}", "localhost"):
            status, _, _ = _http_request(port, "GET", "/health", headers={"Host": valid_host})
            assert status == 200, f"Expected 200 for Host={valid_host}, got {status}"

        # Loopback Origin on arbitrary port allowed.
        status, _, _ = _http_request(
            port,
            "GET",
            "/health",
            headers={"Host": f"127.0.0.1:{port}", "Origin": f"http://localhost:{port}"},
        )
        assert status == 200

        # DNS Rebinding / cross-origin attacks MUST be rejected with 403.
        for bad_host in (f"evil.com:{port}", "127.0.0.1.evil.com:37801", "attacker.local"):
            status, _, _ = _http_request(port, "GET", "/health", headers={"Host": bad_host})
            assert status == 403, f"Expected 403 for Host={bad_host}, got {status}"

        for bad_origin in ("https://evil.com", f"http://evil.com:{port}", "null"):
            status, _, _ = _http_request(
                port,
                "GET",
                "/health",
                headers={"Host": f"127.0.0.1:{port}", "Origin": bad_origin},
            )
            assert status == 403, f"Expected 403 for Origin={bad_origin}, got {status}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_idle_unload_manager_lock_safety_and_recheck() -> None:
    provider = FakeEmbeddingProvider()
    mgr = api_server.IdleUnloadManager(idle_timeout_seconds=0.05, check_interval=0.02)
    mgr.register("embedding", lambda: provider)
    mgr.touch()

    # Wait until idle_timeout has elapsed.
    time.sleep(0.08)

    # Hold _deep_search_lock (simulating an in-flight /deep request) while watchdog tries to unload.
    unload_thread = threading.Thread(target=mgr._check_once)
    with api_server._deep_search_lock:
        unload_thread.start()
        time.sleep(0.03)
        # Watchdog must be blocked on _deep_search_lock, so provider is NOT unloaded yet.
        assert provider.loaded is True
        assert provider.unload_calls == 0
        # In-flight request touches activity before releasing lock.
        mgr.touch()

    unload_thread.join(timeout=2)
    # After acquiring lock, watchdog re-checked _last_activity and skipped unload!
    assert provider.loaded is True
    assert provider.unload_calls == 0

    # Now let it truly go idle without any touch — unload must proceed under lock.
    time.sleep(0.08)
    mgr._check_once()
    assert provider.loaded is False
    assert provider.unload_calls == 1


def test_event_based_index_queue_and_daemon_defaults(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    assert isinstance(api_server._index_queue, threading.Event)
    assert api_server.DAEMON_PORT == 37801
    assert api_server._stdio_redirected is False

    # Verify _background_warmup() calls _unload_mgr.touch() after finishing.
    touched = threading.Event()

    class _SpyUnloadMgr:
        def touch(self) -> None:
            touched.set()

    emb = FakeEmbeddingProvider()
    monkeypatch.setattr(api_server, "DATA_DIR", str(tmp_path))
    monkeypatch.setattr(api_server, "_store", None)
    monkeypatch.setattr(api_server, "_unload_mgr", _SpyUnloadMgr())
    monkeypatch.setattr("akari_mem.embeddings.create_provider", lambda _cfg: emb)
    monkeypatch.setattr("akari_mem.rerank.create_reranker", lambda _cfg: None)
    monkeypatch.setattr(api_server.time, "sleep", lambda _s: None)

    api_server._background_warmup()
    assert api_server._warmup_state == "ready"
    assert touched.is_set()


def test_http_save_update_delete_signal_pending_outbox(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    server, thread, store, _emb, port = _start_test_server(monkeypatch, tmp_path)
    evt = threading.Event()
    monkeypatch.setattr(api_server, "_index_queue", evt)
    try:
        # POST /save persists to SQLite, records pending outbox, and signals Event.
        status, _, body = _http_request(
            port,
            "POST",
            "/save",
            body={"title": "HTTP Outbox", "text": "event-driven chroma sync", "tags": "api_test", "project": "p1"},
        )
        assert status == 200
        mid = body["id"]
        assert body["pending_index"] == 1
        assert evt.is_set()

        assert store.flush_index() == 1
        assert store._collection.count() == 1

        # PUT /update updates SQLite + bumps pending outbox + signals Event.
        evt.clear()
        status, _, upd = _http_request(
            port,
            "PUT",
            "/update",
            body={"id": mid, "tags": "api_test,updated"},
        )
        assert status == 200
        assert upd["reindex_queued"] is True
        assert evt.is_set()
        assert store.flush_index() == 1

        # DELETE /delete removes from SQLite + queues tombstone + signals Event.
        evt.clear()
        status, _, dele = _http_request(port, "DELETE", f"/delete?id={mid}")
        assert status == 200
        assert dele["deleted"] is True
        assert evt.is_set()
        assert store.flush_index() == 1
        assert store._collection.count() == 0
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_noop_put_update_does_not_poison_pending_outbox(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    server, thread, store, _emb, port = _start_test_server(monkeypatch, tmp_path)
    evt = threading.Event()
    monkeypatch.setattr(api_server, "_index_queue", evt)
    try:
        mid = store.save(
            "Stable Title",
            "quantum vector alpha stable content",
            tags="stable",
            project="p1",
        )
        assert store._collection.count() == 1

        evt.clear()
        status, _, upd = _http_request(
            port,
            "PUT",
            "/update",
            body={
                "id": mid,
                "title": "Stable Title",
                "text": "quantum vector alpha stable content",
                "tags": "stable",
                "project": "p1",
            },
        )
        assert status == 200
        assert upd["changed_fields"] == []
        assert upd["reindex_queued"] is False
        assert not evt.is_set()

        # Pending outbox must remain clean so vector search still returns the record.
        conn = sqlite3.connect(store.db_path)
        pending_rows = conn.execute("SELECT id, revision FROM pending").fetchall()
        conn.close()
        assert pending_rows == []

        status, headers, results = _http_request(port, "GET", "/deep?q=quantum&limit=5")
        assert status == 200
        assert headers.get("x-ahm-search-mode") == "hybrid"
        assert [r["id"] for r in results] == [mid]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_flush_index_preserves_pending_tombstone_on_chroma_delete_error(tmp_path: Path) -> None:
    emb = FakeEmbeddingProvider()
    store = MemoryStore(data_dir=str(tmp_path), embedding_provider=emb)
    mid = store.save("To Delete", "quantum alpha delete failure test", project="p1")
    assert store._collection.count() == 1

    # Enqueue a delete tombstone in SQLite.
    conn = sqlite3.connect(store.db_path)
    conn.execute("DELETE FROM memories WHERE id = ?", (mid,))
    conn.commit()
    conn.close()

    original_delete = store._collection.delete

    def failing_delete(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("transient chroma failure")

    store._collection.delete = failing_delete  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="transient chroma failure"):
        store.flush_index()
    store._collection.delete = original_delete  # type: ignore[method-assign]

    # Tombstone must NOT have been acknowledged, and vector stays until retry succeeds.
    conn = sqlite3.connect(store.db_path)
    remaining = conn.execute("SELECT id FROM pending").fetchall()
    conn.close()
    assert remaining == [(mid,)]
    assert store._collection.count() == 1

    # Once Chroma recovers, retry flushes the tombstone and deletes the vector.
    assert store.flush_index() == 1
    assert store._collection.count() == 0
    conn = sqlite3.connect(store.db_path)
    assert conn.execute("SELECT id FROM pending").fetchall() == []
    conn.close()


def test_embedding_model_change_and_startup_warmup_coordination(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Seed store with model v1 and flush so pending is empty.
    v1_store = MemoryStore(
        data_dir=str(tmp_path),
        embedding_provider=FakeEmbeddingProvider("test/model-v1"),
    )
    v1_store.save("Seeded", "quantum vector alpha seeded", project="p1")
    assert v1_store._collection.count() == 1

    # 1) _background_warmup with model v2 detects model change, populates pending,
    #    and signals _index_queue.set().
    evt = threading.Event()
    monkeypatch.setattr(api_server, "DATA_DIR", str(tmp_path))
    monkeypatch.setattr(api_server, "DB_PATH", v1_store.db_path)
    monkeypatch.setattr(api_server, "_store", None)
    monkeypatch.setattr(api_server, "_warmup_state", "idle")
    monkeypatch.setattr(api_server, "_index_queue", evt)
    monkeypatch.setattr(
        "akari_mem.embeddings.create_provider",
        lambda _cfg: FakeEmbeddingProvider("test/model-v2"),
    )
    monkeypatch.setattr("akari_mem.rerank.create_reranker", lambda _cfg: None)
    monkeypatch.setattr(api_server.time, "sleep", lambda _s: None)

    api_server._background_warmup()
    assert api_server._warmup_state == "ready"
    assert api_server._pending_count(v1_store.db_path) == 1
    assert evt.is_set()
    assert api_server._store is not None
    assert api_server._store.flush_index() == 1

    # 2) Synchronous get_store() fallback with model v3 also signals _index_queue.set().
    evt.clear()
    monkeypatch.setattr(api_server, "_store", None)
    monkeypatch.setattr(api_server, "_warmup_state", "idle")
    monkeypatch.setattr(
        "akari_mem.embeddings.create_provider",
        lambda _cfg: FakeEmbeddingProvider("test/model-v3"),
    )
    store_v3 = api_server.get_store()
    assert api_server._pending_count(store_v3.db_path) == 1
    assert evt.is_set()
    assert store_v3.flush_index() == 1

    # 3) Startup coordination: when _warmup_state is set to "loading" before spawning
    #    threads (or entered in _background_warmup before sleeping), a concurrent
    #    get_store() call waits for warmup instead of loading a duplicate provider.
    real_sleep = time.sleep
    create_calls = 0
    warmup_entered_sleep = threading.Event()

    def spy_sleep(seconds: float) -> None:
        if seconds == 0.5:
            warmup_entered_sleep.set()
            real_sleep(0.08)
        else:
            real_sleep(seconds)

    def counting_create_provider(_cfg: Any) -> FakeEmbeddingProvider:
        nonlocal create_calls
        create_calls += 1
        return FakeEmbeddingProvider("test/model-v3")

    monkeypatch.setattr(api_server, "_store", None)
    monkeypatch.setattr(api_server, "_warmup_state", "loading")
    monkeypatch.setattr(api_server.time, "sleep", spy_sleep)
    monkeypatch.setattr("akari_mem.embeddings.create_provider", counting_create_provider)

    warmup_thread = threading.Thread(target=api_server._background_warmup)
    warmup_thread.start()
    assert warmup_entered_sleep.wait(timeout=2)
    # Concurrent get_store() (like _index_worker) must wait on warmup, not double-load.
    got_store = api_server.get_store(timeout=5.0)
    warmup_thread.join(timeout=5)
    assert got_store is api_server._store
    assert create_calls == 1


def test_idle_unload_does_not_evict_slow_deep_or_embed_and_invalid_embed_no_touch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    class SlowFakeEmbeddingProvider(FakeEmbeddingProvider):
        def __init__(self) -> None:
            super().__init__()
            self.delay = 0.0
            self.embed_started = threading.Event()

        def embed(self, texts: list[str]) -> list[list[float]]:
            self.embed_started.set()
            if self.delay > 0:
                time.sleep(self.delay)
            return super().embed(texts)

    provider = SlowFakeEmbeddingProvider()
    server, thread, store, _emb, port = _start_test_server(monkeypatch, tmp_path, provider=provider)
    mgr = api_server.IdleUnloadManager(idle_timeout_seconds=0.04, check_interval=0.02)
    mgr.register("embedding", lambda: provider)
    monkeypatch.setattr(api_server, "_unload_mgr", mgr)
    try:
        store.save("Slow Query Doc", "quantum alpha slow embed test", project="p1")

        # 1) Invalid POST /embed (400) must NOT touch _unload_mgr.
        with mgr._lock:
            mgr._last_activity = 0.0
        status_bad, _, _ = _http_request(port, "POST", "/embed", body={"model": 123, "texts": "invalid"})
        assert status_bad == 400
        with mgr._lock:
            assert mgr._last_activity == 0.0

        # 2) Slow /deep exceeding idle_timeout: watchdog racing on _deep_search_lock
        #    must observe the post-request touch() from finally and NOT unload.
        provider.delay = 0.12
        provider.embed_started.clear()
        mgr.touch()
        time.sleep(0.06)

        deep_result: list[int] = []

        def run_deep() -> None:
            s, _, _ = _http_request(port, "GET", "/deep?q=quantum&limit=5")
            deep_result.append(s)

        req_t = threading.Thread(target=run_deep)
        req_t.start()
        assert provider.embed_started.wait(timeout=2)
        # Wait until idle_timeout elapses from entry touch(), then run watchdog.
        time.sleep(0.06)
        watchdog_t = threading.Thread(target=mgr._check_once)
        watchdog_t.start()
        req_t.join(timeout=5)
        watchdog_t.join(timeout=5)
        assert deep_result == [200]
        assert provider.loaded is True
        assert provider.unload_calls == 0

        # 3) Slow /embed exceeding idle_timeout: same protection via finally touch().
        provider.embed_started.clear()
        mgr.touch()
        time.sleep(0.06)
        embed_result: list[int] = []

        def run_embed() -> None:
            s, _, _ = _http_request(
                port,
                "POST",
                "/embed",
                body={"model": provider.model_name, "texts": ["quantum"]},
            )
            embed_result.append(s)

        req_t2 = threading.Thread(target=run_embed)
        req_t2.start()
        assert provider.embed_started.wait(timeout=2)
        time.sleep(0.06)
        watchdog_t2 = threading.Thread(target=mgr._check_once)
        watchdog_t2.start()
        req_t2.join(timeout=5)
        watchdog_t2.join(timeout=5)
        assert embed_result == [200]
        assert provider.loaded is True
        assert provider.unload_calls == 0
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_duplicate_host_and_origin_headers_rejected(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import socket

    server, thread, _store, _emb, port = _start_test_server(monkeypatch, tmp_path)

    def send_raw(raw_request: bytes) -> int:
        with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
            sock.sendall(raw_request)
            response = sock.recv(4096).decode("iso-8859-1", errors="replace")
        status_line = response.splitlines()[0]
        return int(status_line.split()[1])

    try:
        # Duplicate Host with evil second header must be 403.
        raw_dup_host_evil = (
            f"GET /health HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nHost: evil.com\r\nConnection: close\r\n\r\n"
        ).encode("ascii")
        assert send_raw(raw_dup_host_evil) == 403

        # Duplicate Host even if both are loopback must be 403.
        raw_dup_host_loopback = (
            f"GET /health HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nHost: localhost:{port}\r\nConnection: close\r\n\r\n"
        ).encode("ascii")
        assert send_raw(raw_dup_host_loopback) == 403

        # Duplicate Origin with evil second header must be 403.
        raw_dup_origin_evil = (
            f"GET /health HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{port}\r\n"
            f"Origin: http://127.0.0.1:{port}\r\n"
            f"Origin: https://evil.com\r\n"
            f"Connection: close\r\n\r\n"
        ).encode("ascii")
        assert send_raw(raw_dup_origin_evil) == 403

        # Duplicate Origin even if both are loopback must be 403.
        raw_dup_origin_loopback = (
            f"GET /health HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{port}\r\n"
            f"Origin: http://127.0.0.1:{port}\r\n"
            f"Origin: http://localhost:{port}\r\n"
            f"Connection: close\r\n\r\n"
        ).encode("ascii")
        assert send_raw(raw_dup_origin_loopback) == 403
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_check_port_available_handles_time_wait_and_active_listener() -> None:
    import socket

    # 1) Active listening socket must report unavailable (False).
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    port = listener.getsockname()[1]
    try:
        assert api_server._check_port_available("127.0.0.1", port) is False

        # 2) Establish a loopback TCP connection and close the server side first
        #    so the kernel places ("127.0.0.1", port) into TIME_WAIT.
        client = socket.create_connection(("127.0.0.1", port), timeout=2)
        accepted, _ = listener.accept()
        accepted.sendall(b"bye")
        accepted.close()
        client.recv(16)
        client.close()
    finally:
        listener.close()

    # With SO_REUSEADDR on POSIX, TIME_WAIT must NOT falsely block restart.
    assert api_server._check_port_available("127.0.0.1", port) is True


def test_rerank_endpoint_scores_and_unavailable(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from akari_mem.rerank import NoReranker, Reranker

    class StubReranker(Reranker):
        @property
        def model_name(self) -> str:
            return "BAAI/bge-reranker-v2-m3"

        def rerank(self, query: str, documents: list[dict[str, Any]], top_k: int = 5) -> list[dict[str, Any]]:
            for doc in documents:
                doc["rerank_score"] = 0.91 if "tea" in doc["text"].lower() else 0.0002
            return sorted(documents, key=lambda d: d["rerank_score"], reverse=True)[:top_k]

    server, thread, store, _emb, port = _start_test_server(monkeypatch, tmp_path)
    try:
        # Without reranker (None / NoReranker) -> 503.
        store._reranker = NoReranker()
        status_unavail, _, body_unavail = _http_request(
            port, "POST", "/rerank", body={"query": "tea", "documents": ["oolong tea"]}
        )
        assert status_unavail == 503
        assert "error" in body_unavail

        # With active reranker -> preserves input order and returns [0, 1] scores + model name.
        store._reranker = StubReranker()
        status, _, body = _http_request(
            port,
            "POST",
            "/rerank",
            body={"query": "tea", "documents": ["unrelated server log", "favorite oolong tea"]},
        )
        assert status == 200
        assert body["model"] == "BAAI/bge-reranker-v2-m3"
        assert body["scores"] == pytest.approx([0.0002, 0.91])

        # Empty documents list returns empty scores cleanly.
        status_empty, _, body_empty = _http_request(port, "POST", "/rerank", body={"query": "tea", "documents": []})
        assert status_empty == 200
        assert body_empty["scores"] == []

        # Invalid payload returns 400.
        status_bad, _, _ = _http_request(port, "POST", "/rerank", body={"query": 123, "documents": "bad"})
        assert status_bad == 400
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_build_rerank_passage_preserves_deep_query_anchor() -> None:
    from akari_mem.rerank import _build_rerank_passage

    long_body = ("常规架构说明段落。\n" * 200) + "\n锚点：QUANTUM_ANCHOR_7788 位于超长文档深处。\n" + ("尾注。\n" * 30)
    passage = _build_rerank_passage("QUANTUM_ANCHOR_7788 渐进式披露", "渐进式披露白皮书", long_body, max_chars=900)
    assert len(passage) <= 950
    assert "渐进式披露白皮书" in passage
    assert "QUANTUM_ANCHOR_7788" in passage


def test_rebuild_vectors_reindexes_all_and_serializes_with_flush_index(tmp_path: Path) -> None:
    emb = FakeEmbeddingProvider("test/rebuild-model-v2")
    store = MemoryStore(data_dir=str(tmp_path), embedding_provider=emb)

    # Seed one already-flushed memory and one still-pending memory so both
    # INSERT and ON CONFLICT DO UPDATE branches of rebuild_vectors() execute.
    id1 = store.save("Rebuild Alpha", "quantum alpha vector rebuild", tags="rebuild", project="p1")
    id2 = store.save_sqlite_only("Rebuild Beta", "beta vector pending rebuild", tags="rebuild", project="p1")

    # Inject a stale orphan vector in ChromaDB and outdated model metadata.
    store._collection.add(
        ids=["mem_99999"],
        documents=["stale orphan document"],
        metadatas=[{"sqlite_id": 99999, "title": "Stale", "tags": "", "project": "", "source": ""}],
    )
    store._set_meta("embedding_model", "test/old-model-v1")
    assert store._collection.count() == 2

    # 1) rebuild_vectors() must succeed without SQLite UPSERT syntax errors,
    #    purge stale vectors, re-embed all memories, clear pending, and update meta.
    store.rebuild_vectors()

    assert store._collection.count() == 2
    assert set(store._collection.get(include=[])["ids"]) == {f"mem_{id1}", f"mem_{id2}"}
    assert store._get_meta("embedding_model") == "test/rebuild-model-v2"

    conn = sqlite3.connect(store.db_path)
    assert conn.execute("SELECT id, revision FROM pending").fetchall() == []
    conn.close()

    hits = store.deep_search("quantum alpha vector rebuild", limit=5, project="p1")
    assert id1 in [r["id"] for r in hits]

    # 2) Concurrency safety: a concurrent flush_index() must block on _index_lock
    #    rather than consuming pending rows before rebuild_vectors() clears ChromaDB.
    original_get = store._collection.get
    entered_clear = threading.Event()
    allow_clear_proceed = threading.Event()
    flush_done = threading.Event()
    flush_results: list[int] = []
    errors: list[BaseException] = []

    def paused_get(*args: Any, **kwargs: Any) -> Any:
        if not entered_clear.is_set():
            entered_clear.set()
            allow_clear_proceed.wait(timeout=2.0)
        return original_get(*args, **kwargs)

    def run_rebuild() -> None:
        try:
            store.rebuild_vectors()
        except BaseException as exc:  # pragma: no cover - surfaced via assert
            errors.append(exc)

    def run_flush() -> None:
        try:
            flush_results.append(store.flush_index())
        except BaseException as exc:  # pragma: no cover - surfaced via assert
            errors.append(exc)
        finally:
            flush_done.set()

    store._collection.get = paused_get  # type: ignore[method-assign]
    rebuild_t = threading.Thread(target=run_rebuild)
    flush_t = threading.Thread(target=run_flush)
    try:
        rebuild_t.start()
        assert entered_clear.wait(timeout=2.0)

        flush_t.start()
        # flush_index() must remain blocked on _index_lock while rebuild holds it.
        assert not flush_done.wait(timeout=0.05)

        allow_clear_proceed.set()
        rebuild_t.join(timeout=5.0)
        flush_t.join(timeout=5.0)
    finally:
        allow_clear_proceed.set()
        store._collection.get = original_get  # type: ignore[method-assign]

    assert errors == []
    assert flush_done.is_set()
    assert flush_results == [0]
    assert store._collection.count() == 2
    assert set(store._collection.get(include=[])["ids"]) == {f"mem_{id1}", f"mem_{id2}"}

    conn = sqlite3.connect(store.db_path)
    assert conn.execute("SELECT id, revision FROM pending").fetchall() == []
    conn.close()


def test_deep_search_caps_rerank_pool_to_fetch_k_and_uses_fine_grained_inference_lock(
    tmp_path: Path,
) -> None:
    emb = FakeEmbeddingProvider()
    mps_spy = DeviceSpyReranker("mps")
    store = MemoryStore(data_dir=str(tmp_path), embedding_provider=emb, reranker=mps_spy)

    # Create 40 docs so vector (25) + keyword (25) would exceed fetch_k=25 if uncapped.
    for i in range(40):
        store.save(f"Doc {i}", f"quantum alpha beta item {i}", project="p1")

    lock = threading.Lock()
    lock_states: dict[str, bool] = {}

    orig_embed = emb.embed
    orig_kw = store._keyword_search_safe
    orig_rerank = mps_spy.rerank

    def checked_embed(texts: list[str]) -> list[list[float]]:
        lock_states["embed"] = lock.locked()
        return orig_embed(texts)

    def checked_kw(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        lock_states["keyword"] = lock.locked()
        return orig_kw(*args, **kwargs)

    def checked_rerank(query: str, docs: list[dict[str, Any]], top_k: int = 5) -> list[dict[str, Any]]:
        lock_states["rerank"] = lock.locked()
        return orig_rerank(query, docs, top_k=top_k)

    emb.embed = checked_embed  # type: ignore[method-assign]
    store._keyword_search_safe = checked_kw  # type: ignore[method-assign]
    mps_spy.rerank = checked_rerank  # type: ignore[method-assign]

    hits = store.deep_search("quantum alpha beta", limit=5, inference_lock=lock)
    assert len(hits) == 5
    # Rerank pool is capped at fetch_k (25 on MPS) instead of 2*fetch_k (up to 40-50).
    assert mps_spy.seen_counts[-1] == 25
    # Inference lock is held ONLY during model inference, not during SQLite/FTS5 I/O.
    assert lock_states == {"embed": True, "keyword": False, "rerank": True}


def test_background_warmup_eager_loads_and_primes_local_embedding_and_reranker(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    events: list[str] = []

    class WarmupEmbeddingProvider(FakeEmbeddingProvider):
        def _load(self) -> None:
            events.append("emb._load")

        def embed(self, texts: list[str]) -> list[list[float]]:
            events.append(f"emb.embed:{texts}")
            return super().embed(texts)

    class WarmupReranker:
        model_name = "test/warmup-reranker"

        def _load(self) -> None:
            events.append("rnk._load")

        def score_texts(self, query: str, texts: list[str]) -> list[float]:
            events.append(f"rnk.score_texts:{query}:{texts}")
            return [0.5 for _ in texts]

        def rerank(self, query: str, documents: list[dict[str, Any]], top_k: int = 5) -> list[dict[str, Any]]:
            return documents[:top_k]

    emb = WarmupEmbeddingProvider()
    rnk = WarmupReranker()

    monkeypatch.setattr(api_server, "DATA_DIR", str(tmp_path))
    monkeypatch.setattr(api_server, "DB_PATH", str(tmp_path / "akari-mem.db"))
    monkeypatch.setattr(api_server, "_store", None)
    monkeypatch.setattr(api_server, "_warmup_state", "idle")
    monkeypatch.setattr(api_server, "_warmup_error", "")
    monkeypatch.setattr(api_server.time, "sleep", lambda _s: None)
    monkeypatch.setattr("akari_mem.embeddings.create_provider", lambda _cfg: emb)
    monkeypatch.setattr("akari_mem.rerank.create_reranker", lambda _cfg: rnk)

    api_server._background_warmup()

    assert api_server._warmup_state == "ready"
    assert "emb._load" in events
    assert "emb.embed:['warmup']" in events
    assert "rnk._load" in events
    assert "rnk.score_texts:warmup:['warmup']" in events
    assert events.index("emb._load") < events.index("emb.embed:['warmup']")
    assert events.index("rnk._load") < events.index("rnk.score_texts:warmup:['warmup']")

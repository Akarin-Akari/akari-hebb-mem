"""Tests for seen_turns deduplication, atomic content+embedding updates, and sqlite-vec delete guards."""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

import hebb.server.routers.memories as memories_router
from hebb.agents.consolidation_agent import ConsolidationAgent
from hebb.agents.recall_agent import RecallAgent
from hebb.config.settings import Settings
from hebb.graph.knowledge_graph import KnowledgeGraph
from hebb.models.memory import MemoryCreate, MemoryMetadata, MemoryUpdate
from hebb.retrieval.searcher import MemorySearcher
from hebb.server.routers.agent_sync import AgentSyncRequest, list_sessions, sync_sessions
from hebb.storage.factory import create_stores
from hebb.storage.migrations import get_connection, initialize_schema
from hebb.storage.sqlite_store import EmbeddingDimensionError, SQLiteMemoryStore
from hebb.storage.turns import turn_receipt


def _unit_vec(dim: int, hot_index: int) -> list[float]:
    vec = [0.0] * dim
    vec[hot_index] = 1.0
    return vec


class _FailingEmbedder:
    """Embedder double that raises on embed()."""

    dimension = 4

    async def embed(self, text: str) -> list[float]:
        raise RuntimeError("embedding provider unavailable")

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        raise RuntimeError("embedding provider unavailable")

    async def aclose(self) -> None:
        return None


class _FixedEmbedder:
    """Deterministic embedder for sync tests."""

    dimension = 4

    async def embed(self, text: str) -> list[float]:
        return _unit_vec(self.dimension, 0)

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [_unit_vec(self.dimension, 0) for _ in texts]

    async def aclose(self) -> None:
        return None


class _FailOnSqlConnection:
    """Proxy around aiosqlite.Connection that raises on a matching SQL substring."""

    def __init__(self, conn: Any, *, fail_on: str, error_message: str = "simulated sql failure") -> None:
        self._conn = conn
        self.fail_on = fail_on
        self.error_message = error_message
        self.executed_sql: list[str] = []

    async def execute(self, sql: str, parameters: Any = None) -> Any:
        self.executed_sql.append(sql)
        if self.fail_on in sql:
            raise RuntimeError(self.error_message)
        if parameters is None:
            return await self._conn.execute(sql)
        return await self._conn.execute(sql, parameters)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._conn, name)


class _FakePGTransaction:
    """Async context manager that tracks PG transaction entry, commit, and rollback."""

    def __init__(self, conn: _FakePGConnection) -> None:
        self._conn = conn

    async def __aenter__(self) -> _FakePGTransaction:
        self._conn._in_transaction = True
        self._conn.tx_entered += 1
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: Any,
    ) -> bool:
        self._conn._in_transaction = False
        if exc_type is None:
            self._conn.tx_committed += 1
        else:
            self._conn.tx_rolled_back += 1
            self._conn.tx_exceptions.append(exc_type)
        # Never swallow exceptions raised inside the transaction block.
        return False


class _FakePGConnection:
    """Fake asyncpg connection that records SQL calls with transaction state."""

    def __init__(self) -> None:
        self._in_transaction = False
        self.tx_entered = 0
        self.tx_committed = 0
        self.tx_rolled_back = 0
        self.tx_exceptions: list[type[BaseException]] = []
        self.calls: list[tuple[str, str, tuple[Any, ...], bool]] = []
        self.execute_handler: Callable[[str, tuple[Any, ...]], str] | None = None
        self.fetchrow_handler: Callable[[str, tuple[Any, ...]], dict[str, Any] | None] | None = None
        self.fetch_result: list[tuple[Any, ...]] = []
        self.fail_on_execute: tuple[str, Exception] | None = None

    def transaction(self) -> _FakePGTransaction:
        return _FakePGTransaction(self)

    def reset_tracking(self) -> None:
        self.tx_entered = 0
        self.tx_committed = 0
        self.tx_rolled_back = 0
        self.tx_exceptions.clear()
        self.calls.clear()

    async def execute(self, sql: str, *args: Any) -> str:
        self.calls.append(("execute", sql, args, self._in_transaction))
        if self.fail_on_execute is not None:
            pattern, exc = self.fail_on_execute
            if pattern in sql:
                raise exc
        if self.execute_handler is not None:
            return self.execute_handler(sql, args)
        return "INSERT 0 1"

    async def fetchrow(self, sql: str, *args: Any) -> dict[str, Any] | None:
        self.calls.append(("fetchrow", sql, args, self._in_transaction))
        if self.fetchrow_handler is not None:
            return self.fetchrow_handler(sql, args)
        return None

    async def fetch(self, sql: str, *args: Any) -> list[tuple[Any, ...]]:
        self.calls.append(("fetch", sql, args, self._in_transaction))
        return list(self.fetch_result)


class _FakePGPoolAcquire:
    """Async context manager yielding a _FakePGConnection."""

    def __init__(self, conn: _FakePGConnection) -> None:
        self._conn = conn

    async def __aenter__(self) -> _FakePGConnection:
        return self._conn

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        return False


class _FakePGPool:
    """Fake asyncpg pool backed by a single _FakePGConnection."""

    def __init__(self, conn: _FakePGConnection) -> None:
        self._conn = conn
        self.close = AsyncMock()

    def acquire(self) -> _FakePGPoolAcquire:
        return _FakePGPoolAcquire(self._conn)


def _pg_row(memory_id: str, content: str, metadata: MemoryMetadata, source: str | None) -> dict[str, Any]:
    return {
        "id": memory_id,
        "partition_id": "mem_hippocampus",
        "content": content,
        "importance_score": 5.0,
        "tags": [],
        "metadata": json.dumps(metadata.model_dump(exclude_none=True)),
        "source": source,
        "created_at": "2026-06-30T00:00:00+00:00",
        "updated_at": "2026-06-30T00:00:01+00:00",
        "last_accessed_at": "2026-06-30T00:00:00+00:00",
        "access_count": 0,
        "expires_at": None,
    }


async def _make_pg_harness(monkeypatch: pytest.MonkeyPatch) -> tuple[Any, _FakePGConnection]:
    conn = _FakePGConnection()
    pool = _FakePGPool(conn)
    driver = MagicMock()
    driver.create_pool = AsyncMock(return_value=pool)
    monkeypatch.setitem(sys.modules, "asyncpg", driver)
    settings = Settings(storage_type="postgresql", pg_url="postgresql://mock.invalid/test", embedding_dim=2)
    ctx = await create_stores(settings)
    return ctx, conn


def _codex_message(role: str, text: str) -> str:
    block_type = "output_text" if role == "assistant" else "input_text"
    return json.dumps(
        {
            "timestamp": "2026-06-30T01:02:03.000Z",
            "type": "response_item",
            "payload": {"type": "message", "role": role, "content": [{"type": block_type, "text": text}]},
        }
    )


def _write_codex_session(home: Path) -> None:
    archived = home / "archived_sessions"
    archived.mkdir(parents=True, exist_ok=True)
    (archived / "rollout-2026-06-30T01-02-03-session-seen.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "timestamp": "2026-06-30T01:00:00.000Z",
                        "type": "session_meta",
                        "payload": {"id": "session-seen", "cwd": "/tmp/repo"},
                    }
                ),
                _codex_message("user", "Remember this consolidated turn."),
                _codex_message("assistant", "Understood and recorded."),
            ]
        )
        + "\n",
        encoding="utf-8",
    )


def test_turn_receipt_extracts_host_session_and_turn() -> None:
    """turn_receipt extracts (host, session_id, turn) only for hippocampus turns with known sources."""
    for source, expected_host in (
        ("hook:stop", "claude_code"),
        ("hook:codex-stop", "codex"),
        ("hook:antigravity-stop", "antigravity"),
        ("sync:claude_code", "claude_code"),
        ("sync:codex", "codex"),
    ):
        payload = MemoryCreate(
            content="turn content",
            partition_id="mem_hippocampus",
            source=source,
            metadata=MemoryMetadata(session_id="sess-1", turn=3),
        )
        assert turn_receipt(payload) == (expected_host, "sess-1", 3)

    # Non-hippocampus partition is ignored.
    assert (
        turn_receipt(
            MemoryCreate(
                content="long-term fact",
                partition_id="mem_semantic",
                source="sync:codex",
                metadata=MemoryMetadata(session_id="sess-1", turn=3),
            )
        )
        is None
    )

    # Unknown or missing source is ignored.
    assert (
        turn_receipt(
            MemoryCreate(
                content="manual note",
                partition_id="mem_hippocampus",
                source="manual",
                metadata=MemoryMetadata(session_id="sess-1", turn=3),
            )
        )
        is None
    )

    # Missing session_id or turn is ignored (turn=0 is valid).
    assert turn_receipt(
        MemoryCreate(
            content="turn zero",
            partition_id="mem_hippocampus",
            source="sync:codex",
            metadata=MemoryMetadata(session_id="sess-1", turn=0),
        )
    ) == ("codex", "sess-1", 0)
    assert (
        turn_receipt(
            MemoryCreate(
                content="missing turn",
                partition_id="mem_hippocampus",
                source="sync:codex",
                metadata=MemoryMetadata(session_id="sess-1"),
            )
        )
        is None
    )
    assert (
        turn_receipt(
            MemoryCreate(
                content="missing session",
                partition_id="mem_hippocampus",
                source="sync:codex",
                metadata=MemoryMetadata(turn=1),
            )
        )
        is None
    )


@pytest.mark.asyncio
async def test_seen_turns_survives_hippocampus_deletion(memory_store: SQLiteMemoryStore) -> None:
    """Deleting a consolidated hippocampus turn must leave its seen_turns receipt intact."""
    mem = await memory_store.create(
        MemoryCreate(
            content="User prefers pytest over unittest",
            partition_id="mem_hippocampus",
            source="sync:codex",
            metadata=MemoryMetadata(session_id="sess-alpha", turn=2),
        )
    )

    assert await memory_store.has_seen_turn("codex", "sess-alpha", 2) is True
    assert await memory_store.has_seen_turn("codex", "sess-alpha", 99) is False
    assert ("codex", "sess-alpha", 2) in await memory_store.seen_turns()

    deleted = await memory_store.delete(mem.id)
    assert deleted is True
    assert await memory_store.get(mem.id) is None

    # Receipt persists after deletion.
    assert await memory_store.has_seen_turn("codex", "sess-alpha", 2) is True
    assert ("codex", "sess-alpha", 2) in await memory_store.seen_turns()


@pytest.mark.asyncio
async def test_record_seen_turn_and_duplicate_idempotency(memory_store: SQLiteMemoryStore) -> None:
    """record_seen_turn() and repeated create() with duplicate (host, session_id, turn) are idempotent."""
    # Direct record_seen_turn() repeated calls do not raise and store a single receipt.
    await memory_store.record_seen_turn("codex", "sess-manual", 4)
    await memory_store.record_seen_turn("codex", "sess-manual", 4)
    assert await memory_store.has_seen_turn("codex", "sess-manual", 4) is True
    assert ("codex", "sess-manual", 4) in await memory_store.seen_turns()
    cur = await memory_store.db.execute(
        "SELECT COUNT(*) FROM seen_turns WHERE host = ? AND session_id = ? AND turn = ?",
        ("codex", "sess-manual", 4),
    )
    row = await cur.fetchone()
    assert row is not None and row[0] == 1

    # Repeated create() with sync source (fresh UUIDs) inserts into seen_turns idempotently.
    sync_payload = MemoryCreate(
        content="sync duplicate turn",
        partition_id="mem_hippocampus",
        source="sync:codex",
        metadata=MemoryMetadata(session_id="sess-sync-dup", turn=1),
    )
    first_sync = await memory_store.create(sync_payload)
    second_sync = await memory_store.create(sync_payload)
    assert first_sync.id != second_sync.id
    assert await memory_store.has_seen_turn("codex", "sess-sync-dup", 1) is True
    cur = await memory_store.db.execute(
        "SELECT COUNT(*) FROM seen_turns WHERE host = ? AND session_id = ? AND turn = ?",
        ("codex", "sess-sync-dup", 1),
    )
    row = await cur.fetchone()
    assert row is not None and row[0] == 1

    # Repeated create() with hook source (retry collapse branch) also records seen_turns idempotently.
    hook_payload = MemoryCreate(
        content="hook retry turn",
        partition_id="mem_hippocampus",
        source="hook:stop",
        metadata=MemoryMetadata(session_id="sess-hook-dup", turn=3),
    )
    first_hook = await memory_store.create(hook_payload)
    second_hook = await memory_store.create(hook_payload)
    assert second_hook.id == first_hook.id
    assert await memory_store.has_seen_turn("claude_code", "sess-hook-dup", 3) is True
    cur = await memory_store.db.execute(
        "SELECT COUNT(*) FROM seen_turns WHERE host = ? AND session_id = ? AND turn = ?",
        ("claude_code", "sess-hook-dup", 3),
    )
    row = await cur.fetchone()
    assert row is not None and row[0] == 1


@pytest.mark.asyncio
async def test_seen_turns_migration_idempotency(tmp_path: Path) -> None:
    """Calling initialize_schema repeatedly must preserve existing seen_turns rows."""
    db_path = str(tmp_path / "migration_idempotent.db")
    conn = await get_connection(db_path, load_vec=True)
    try:
        await initialize_schema(conn, embedding_dim=4, create_vec_table=True)
        store = SQLiteMemoryStore(conn)
        await store.record_seen_turn("codex", "sess-mig", 0)
        await store.create(
            MemoryCreate(
                content="migration receipt row",
                partition_id="mem_hippocampus",
                source="hook:stop",
                metadata=MemoryMetadata(session_id="sess-mig", turn=1),
            ),
            embedding=_unit_vec(4, 0),
        )

        # Re-run migrations in both vector and keyword modes.
        await initialize_schema(conn, embedding_dim=4, create_vec_table=True)
        await initialize_schema(conn, embedding_dim=4, create_vec_table=False)

        assert await store.seen_turns() == {("codex", "sess-mig", 0), ("claude_code", "sess-mig", 1)}
        assert await store.has_seen_turn("codex", "sess-mig", 0) is True
        assert await store.has_seen_turn("claude_code", "sess-mig", 1) is True
    finally:
        await conn.close()


@pytest.mark.asyncio
async def test_sqlite_create_rolls_back_seen_turns_on_mid_transaction_failure(tmp_path: Path) -> None:
    """A mid-transaction failure after inserting into seen_turns must roll back the receipt too."""
    db_path = str(tmp_path / "create_rollback.db")
    conn = await get_connection(db_path, load_vec=True)
    try:
        await initialize_schema(conn, embedding_dim=4, create_vec_table=True)
        proxy = _FailOnSqlConnection(
            conn,
            fail_on="INSERT INTO memory_embeddings",
            error_message="simulated vec0 insert failure",
        )
        store = SQLiteMemoryStore(proxy)  # type: ignore[arg-type]

        with pytest.raises(RuntimeError, match="simulated vec0 insert failure"):
            await store.create(
                MemoryCreate(
                    content="should roll back with seen_turns",
                    partition_id="mem_hippocampus",
                    source="sync:codex",
                    metadata=MemoryMetadata(session_id="sess-abort", turn=7),
                ),
                embedding=_unit_vec(4, 0),
            )

        # Confirm seen_turns INSERT actually executed before the injected failure.
        assert any("INSERT OR IGNORE INTO seen_turns" in sql for sql in proxy.executed_sql)
        assert any("INSERT INTO memory_embeddings" in sql for sql in proxy.executed_sql)

        # Verify the entire transaction (memories + seen_turns) rolled back cleanly.
        clean_store = SQLiteMemoryStore(conn)
        assert await clean_store.has_seen_turn("codex", "sess-abort", 7) is False
        assert await clean_store.seen_turns() == set()
        assert await clean_store.get_by_partition("mem_hippocampus") == []
    finally:
        await conn.close()


@pytest.mark.asyncio
async def test_atomic_update_writes_content_and_embedding_together(tmp_path: Path) -> None:
    """update(..., embedding=...) updates content, FTS5, and memory_embeddings in one transaction."""
    db_path = str(tmp_path / "atomic.db")
    conn = await get_connection(db_path, load_vec=True)
    try:
        await initialize_schema(conn, embedding_dim=4, create_vec_table=True)
        store = SQLiteMemoryStore(conn)

        created = await store.create(
            MemoryCreate(content="initial banana text", partition_id="mem_semantic"),
            embedding=_unit_vec(4, 0),
        )

        new_vec = _unit_vec(4, 2)
        updated = await store.update(
            created.id,
            MemoryUpdate(content="updated mango text"),
            embedding=new_vec,
        )
        assert updated is not None
        assert updated.content == "updated mango text"

        # FTS5 reflects new content.
        kw_hits = await store.search_by_keyword("mango", top_k=5)
        assert [m.id for m, _ in kw_hits] == [created.id]

        # Vector store reflects new embedding.
        vectors = await store.normalized_vectors([created.id])
        assert created.id in vectors
        assert np.allclose(vectors[created.id], np.array(new_vec, dtype=np.float32))
    finally:
        await conn.close()


@pytest.mark.asyncio
async def test_atomic_update_rollback_when_embedding_write_fails(tmp_path: Path) -> None:
    """If embedding write fails during atomic update, content and FTS5 remain rolled back."""
    db_path = str(tmp_path / "rollback.db")
    conn = await get_connection(db_path, load_vec=True)
    try:
        await initialize_schema(conn, embedding_dim=4, create_vec_table=True)
        store = SQLiteMemoryStore(conn)

        original_vec = _unit_vec(4, 0)
        created = await store.create(
            MemoryCreate(content="original cedar fact", partition_id="mem_semantic"),
            embedding=original_vec,
        )

        # Case 1: wrong embedding dimension raises and leaves content + vector untouched.
        with pytest.raises(EmbeddingDimensionError):
            await store.update(
                created.id,
                MemoryUpdate(content="should not persist"),
                embedding=[1.0, 2.0],
            )

        fetched = await store.get(created.id)
        assert fetched is not None
        assert fetched.content == "original cedar fact"
        vectors = await store.normalized_vectors([created.id])
        assert np.allclose(vectors[created.id], np.array(original_vec, dtype=np.float32))

        # Case 2: failure raised from update_embedding rolls back content + FTS5 too.
        async def _boom(memory_id: str, embedding: list[float]) -> None:
            raise RuntimeError("simulated vec write failure")

        store.update_embedding = _boom  # type: ignore[method-assign]
        with pytest.raises(RuntimeError, match="simulated vec write failure"):
            await store.update(
                created.id,
                MemoryUpdate(content="corrupted half write"),
                embedding=_unit_vec(4, 1),
            )

        after = await store.get(created.id)
        assert after is not None
        assert after.content == "original cedar fact"
        assert [m.id for m, _ in await store.search_by_keyword("cedar", top_k=5)] == [created.id]
        assert await store.search_by_keyword("corrupted", top_k=5) == []

        # Case 3: DELETE FROM memory_embeddings executes inside _replace_embedding, then the
        # subsequent INSERT fails — rollback must restore content, FTS5, and the deleted vec0 row.
        proxy = _FailOnSqlConnection(
            conn,
            fail_on="INSERT INTO memory_embeddings",
            error_message="simulated vec0 insert failure after delete",
        )
        failing_store = SQLiteMemoryStore(proxy)  # type: ignore[arg-type]
        with pytest.raises(RuntimeError, match="simulated vec0 insert failure after delete"):
            await failing_store.update(
                created.id,
                MemoryUpdate(content="post-delete partial update"),
                embedding=_unit_vec(4, 2),
            )

        # Verify DELETE FROM memory_embeddings actually ran before INSERT raised.
        delete_indices = [i for i, sql in enumerate(proxy.executed_sql) if "DELETE FROM memory_embeddings" in sql]
        insert_indices = [i for i, sql in enumerate(proxy.executed_sql) if "INSERT INTO memory_embeddings" in sql]
        assert delete_indices and insert_indices and delete_indices[0] < insert_indices[0]

        clean_store = SQLiteMemoryStore(conn)
        after_post_delete = await clean_store.get(created.id)
        assert after_post_delete is not None
        assert after_post_delete.content == "original cedar fact"
        assert [m.id for m, _ in await clean_store.search_by_keyword("cedar", top_k=5)] == [created.id]
        assert await clean_store.search_by_keyword("post-delete", top_k=5) == []
        restored_vectors = await clean_store.normalized_vectors([created.id])
        assert created.id in restored_vectors
        assert np.allclose(restored_vectors[created.id], np.array(original_vec, dtype=np.float32))
        vec_hits = await clean_store.search_by_vector(original_vec, top_k=5)
        assert [m.id for m, _ in vec_hits] == [created.id]
    finally:
        await conn.close()


@pytest.mark.asyncio
async def test_sqlite_vec_keyword_mode_delete_guard_with_existing_embeddings(tmp_path: Path) -> None:
    """Switching from embedding_enabled=True to False must not crash on update(), delete(), or delete_expired()."""
    db_path = str(tmp_path / "switch_mode.db")

    # Step 1: Initialize with embeddings enabled and store vector-backed memories.
    conn1 = await get_connection(db_path, load_vec=True)
    try:
        await initialize_schema(conn1, embedding_dim=4, create_vec_table=True)
        store1 = SQLiteMemoryStore(conn1)
        mem_to_update = await store1.create(
            MemoryCreate(content="embedded fact to update", partition_id="mem_semantic"),
            embedding=_unit_vec(4, 0),
        )
        mem_to_delete = await store1.create(
            MemoryCreate(content="embedded fact to delete", partition_id="mem_semantic"),
            embedding=_unit_vec(4, 1),
        )
        mem_to_expire = await store1.create(
            MemoryCreate(content="embedded fact to expire", partition_id="mem_semantic"),
            embedding=_unit_vec(4, 2),
        )
        await store1.update_expiry(mem_to_expire.id, "2000-01-01T00:00:00+00:00")
    finally:
        await conn1.close()

    # Step 2: Reopen in keyword-only mode (load_vec=False, create_vec_table=False).
    # Existing memory_embeddings causes get_connection() to load sqlite-vec so stale vectors can be cleaned up.
    conn2 = await get_connection(db_path, load_vec=False)
    try:
        await initialize_schema(conn2, embedding_dim=4, create_vec_table=False)
        store2 = SQLiteMemoryStore(conn2)
        existing_vectors = await store2.normalized_vectors([mem_to_update.id, mem_to_delete.id, mem_to_expire.id])
        assert set(existing_vectors) == {mem_to_update.id, mem_to_delete.id, mem_to_expire.id}

        updated = await store2.update(
            mem_to_update.id,
            MemoryUpdate(content="updated in keyword mode"),
            embedding=[],
        )
        assert updated is not None
        assert updated.content == "updated in keyword mode"
        assert await store2.normalized_vectors([mem_to_update.id]) == {}
        assert [m.id for m, _ in await store2.search_by_keyword("keyword mode", top_k=5)] == [mem_to_update.id]

        expired_ids = await store2.delete_expired()
        assert expired_ids == [mem_to_expire.id]
        assert await store2.get(mem_to_expire.id) is None
        assert await store2.normalized_vectors([mem_to_expire.id]) == {}

        assert await store2.delete(mem_to_delete.id) is True
        assert await store2.get(mem_to_delete.id) is None
        assert await store2.normalized_vectors([mem_to_delete.id]) == {}
    finally:
        await conn2.close()

    # Step 3: Fresh keyword-only DB with NO memory_embeddings table also updates, expires, and deletes cleanly.
    kw_db_path = str(tmp_path / "keyword_only.db")
    conn3 = await get_connection(kw_db_path, load_vec=False)
    try:
        await initialize_schema(conn3, embedding_dim=4, create_vec_table=False)
        cur = await conn3.execute("SELECT 1 FROM sqlite_master WHERE name = 'memory_embeddings'")
        assert await cur.fetchone() is None

        store3 = SQLiteMemoryStore(conn3)
        mem3 = await store3.create(MemoryCreate(content="keyword only fact", partition_id="mem_semantic"))
        mem3_expire = await store3.create(MemoryCreate(content="keyword only expiring", partition_id="mem_semantic"))
        await store3.update_expiry(mem3_expire.id, "2000-01-01T00:00:00+00:00")

        updated3 = await store3.update(
            mem3.id,
            MemoryUpdate(content="refreshed keyword only fact"),
            embedding=[],
        )
        assert updated3 is not None
        assert updated3.content == "refreshed keyword only fact"
        assert [m.id for m, _ in await store3.search_by_keyword("refreshed", top_k=5)] == [mem3.id]

        assert await store3.delete_expired() == [mem3_expire.id]
        assert await store3.get(mem3_expire.id) is None

        assert await store3.normalized_vectors([mem3.id]) == {}
        assert await store3.delete(mem3.id) is True
        assert await store3.get(mem3.id) is None
    finally:
        await conn3.close()


@pytest.mark.asyncio
async def test_patch_endpoint_leaves_content_unchanged_if_embedder_fails(tmp_path: Path) -> None:
    """PATCH /memories/{id} must compute embedding BEFORE writing so embed failure keeps old content."""
    db_path = str(tmp_path / "patch_fail.db")
    conn = await get_connection(db_path, load_vec=True)
    try:
        await initialize_schema(conn, embedding_dim=4, create_vec_table=True)
        store = SQLiteMemoryStore(conn)
        original_vec = _unit_vec(4, 1)
        mem = await store.create(
            MemoryCreate(content="stable original content", partition_id="mem_semantic"),
            embedding=original_vec,
        )

        with pytest.raises(RuntimeError, match="embedding provider unavailable"):
            await memories_router.update_memory(
                memory_id=mem.id,
                data=MemoryUpdate(content="new content that cannot embed"),
                store=store,
                embedder=_FailingEmbedder(),
            )

        fetched = await store.get(mem.id)
        assert fetched is not None
        assert fetched.content == "stable original content"
        vectors = await store.normalized_vectors([mem.id])
        assert np.allclose(vectors[mem.id], np.array(original_vec, dtype=np.float32))
    finally:
        await conn.close()


@pytest.mark.asyncio
async def test_agent_sync_skips_already_seen_deleted_turn(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """agent_sync must skip historical turns already recorded in seen_turns after hippocampus deletion."""
    codex_home = tmp_path / "codex"
    _write_codex_session(codex_home)
    monkeypatch.setenv("CODEX_HOME", str(codex_home))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "claude"))

    db_path = str(tmp_path / "agent_sync.db")
    conn = await get_connection(db_path, load_vec=True)
    try:
        await initialize_schema(conn, embedding_dim=4, create_vec_table=True)
        store = SQLiteMemoryStore(conn)
        embedder = _FixedEmbedder()

        # First sync imports the turn into hippocampus and records seen_turns.
        first = await sync_sessions(AgentSyncRequest(host="codex"), store=store, embedder=embedder)
        assert first.memories_created == 1
        assert first.skipped_existing == 0

        # Simulate consolidation deleting the hippocampus memory.
        hippo_rows = await store.get_by_partition("mem_hippocampus")
        assert len(hippo_rows) == 1
        assert await store.delete(hippo_rows[0].id) is True
        assert await store.get_by_partition("mem_hippocampus") == []

        # list_sessions still reports the turn as synced.
        sessions = await list_sessions(host="codex", limit=10, store=store)
        assert len(sessions) == 1
        assert sessions[0].synced_turns == 1
        assert sessions[0].unsynced_turns == 0

        # Subsequent sync skips the deleted historical turn rather than re-importing it.
        second = await sync_sessions(AgentSyncRequest(host="codex"), store=store, embedder=embedder)
        assert second.memories_created == 0
        assert second.skipped_existing == 1
        assert await store.get_by_partition("mem_hippocampus") == []
    finally:
        await conn.close()


@pytest.mark.asyncio
async def test_consolidation_conflict_update_atomic_embed_before_write(
    mock_llm: AsyncMock, partition_store, tmp_path: Path
) -> None:
    """Consolidation conflict update must embed BEFORE writing so embed failure keeps original memory."""
    db_path = str(tmp_path / "consolidation_atomic.db")
    conn = await get_connection(db_path, load_vec=True)
    try:
        await initialize_schema(conn, embedding_dim=4, create_vec_table=True)
        store = SQLiteMemoryStore(conn)
        existing = await store.create(
            MemoryCreate(content="User lives in Tokyo", partition_id="mem_semantic"),
            embedding=_unit_vec(4, 0),
        )
        kg = KnowledgeGraph(tmp_path / "kg.json")
        recall_agent = RecallAgent(
            llm=mock_llm,
            searcher=MemorySearcher(store=store, embedder=_FailingEmbedder()),
        )
        agent = ConsolidationAgent(
            llm=mock_llm,
            recall_agent=recall_agent,
            memory_store=store,
            partition_store=partition_store,
            knowledge_graph=kg,
            embedder=_FailingEmbedder(),
        )

        with pytest.raises(RuntimeError, match="embedding provider unavailable"):
            await agent._apply_conflict_update(existing.id, "User moved to Osaka")

        fetched = await store.get(existing.id)
        assert fetched is not None
        assert fetched.content == "User lives in Tokyo"
    finally:
        await conn.close()


@pytest.mark.asyncio
async def test_pg_seen_turns_and_atomic_update(monkeypatch: pytest.MonkeyPatch) -> None:
    """PG storage runs seen_turns migration, record/has_seen_turn, and transactional create/update."""
    ctx, conn = await _make_pg_harness(monkeypatch)
    try:
        assert any(
            method == "execute" and "CREATE TABLE IF NOT EXISTS seen_turns" in sql for method, sql, _, _ in conn.calls
        )

        store = ctx.memory_store
        data = MemoryCreate(
            content="pg fixture",
            partition_id="mem_hippocampus",
            source="sync:codex",
            metadata=MemoryMetadata(session_id="session-pg", turn=1),
        )

        # Configure fake PG responses for create, has_seen_turn, seen_turns, and update.
        conn.fetch_result = [("codex", "session-pg", 1)]

        def _fetchrow(sql: str, args: tuple[Any, ...]) -> dict[str, Any] | None:
            if "FROM seen_turns" in sql:
                return {"?column?": 1} if args == ("codex", "session-pg", 1) else None
            if "UPDATE memories" in sql:
                return _pg_row(str(args[-1]), str(args[0]), data.metadata, data.source)
            insert_calls = [c for c in conn.calls if c[0] == "execute" and "INSERT INTO memories" in c[1]]
            insert_args = insert_calls[-1][2]
            return _pg_row(str(insert_args[0]), str(insert_args[2]), data.metadata, data.source)

        conn.fetchrow_handler = _fetchrow

        # Transactional create(): memories + seen_turns + memory_embeddings all execute inside transaction.
        conn.reset_tracking()
        created = await store.create(data, [1.0, 0.0])
        assert created.content == "pg fixture"
        assert conn.tx_entered == 1
        assert conn.tx_committed == 1
        assert conn.tx_rolled_back == 0
        tx_execs = [(sql, args) for m, sql, args, in_tx in conn.calls if m == "execute" and in_tx]
        assert any("INSERT INTO memories" in sql for sql, _ in tx_execs)
        assert any(
            "INSERT INTO seen_turns" in sql and "ON CONFLICT DO NOTHING" in sql and args == ("codex", "session-pg", 1)
            for sql, args in tx_execs
        )
        assert any("INSERT INTO memory_embeddings" in sql for sql, _ in tx_execs)

        # has_seen_turn() and seen_turns()
        assert await store.has_seen_turn("codex", "session-pg", 1) is True
        assert await store.has_seen_turn("codex", "session-pg", 99) is False
        assert await store.seen_turns() == {("codex", "session-pg", 1)}

        # record_seen_turn() is idempotent via ON CONFLICT DO NOTHING.
        conn.reset_tracking()
        await store.record_seen_turn("codex", "session-pg", 2)
        await store.record_seen_turn("codex", "session-pg", 2)
        record_calls = [
            (sql, args) for m, sql, args, _ in conn.calls if m == "execute" and "INSERT INTO seen_turns" in sql
        ]
        assert len(record_calls) == 2
        assert all("ON CONFLICT DO NOTHING" in sql and args == ("codex", "session-pg", 2) for sql, args in record_calls)

        # Transactional update(..., embedding=[...]): UPDATE memories + upsert memory_embeddings in one tx.
        conn.reset_tracking()
        updated = await store.update(created.id, MemoryUpdate(content="pg updated"), embedding=[0.0, 1.0])
        assert updated is not None
        assert updated.content == "pg updated"
        assert conn.tx_entered == 1
        assert conn.tx_committed == 1
        assert conn.tx_rolled_back == 0
        assert any(m == "fetchrow" and "UPDATE memories" in sql and in_tx for m, sql, _, in_tx in conn.calls)
        assert any(
            m == "execute"
            and "INSERT INTO memory_embeddings" in sql
            and "ON CONFLICT (memory_id) DO UPDATE" in sql
            and in_tx
            for m, sql, _, in_tx in conn.calls
        )
    finally:
        await ctx.close()


@pytest.mark.asyncio
async def test_pg_transaction_rollback_on_embedding_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    """PGMemoryStore.create() and update() must roll back and propagate when memory_embeddings insert fails."""
    ctx, conn = await _make_pg_harness(monkeypatch)
    try:
        store = ctx.memory_store
        data = MemoryCreate(
            content="pg rollback fixture",
            partition_id="mem_hippocampus",
            source="sync:codex",
            metadata=MemoryMetadata(session_id="session-pg-rb", turn=5),
        )

        # Case 1: create() fails mid-transaction on INSERT INTO memory_embeddings.
        conn.reset_tracking()
        conn.fail_on_execute = ("INSERT INTO memory_embeddings", RuntimeError("pgvector create failed"))
        with pytest.raises(RuntimeError, match="pgvector create failed"):
            await store.create(data, [1.0, 0.0])

        assert conn.tx_entered == 1
        assert conn.tx_committed == 0
        assert conn.tx_rolled_back == 1
        assert conn.tx_exceptions == [RuntimeError]
        tx_execs = [sql for m, sql, _, in_tx in conn.calls if m == "execute" and in_tx]
        assert any("INSERT INTO memories" in sql for sql in tx_execs)
        assert any("INSERT INTO seen_turns" in sql for sql in tx_execs)
        assert any("INSERT INTO memory_embeddings" in sql for sql in tx_execs)
        # self.get() must not run after rollback.
        assert not any(m == "fetchrow" and "SELECT * FROM memories" in sql for m, sql, _, _ in conn.calls)

        # Case 2: update() fails mid-transaction on INSERT INTO memory_embeddings.
        conn.reset_tracking()
        conn.fetchrow_handler = lambda sql, args: (
            _pg_row(str(args[-1]), str(args[0]), data.metadata, data.source) if "UPDATE memories" in sql else None
        )
        conn.fail_on_execute = ("INSERT INTO memory_embeddings", RuntimeError("pgvector update failed"))
        with pytest.raises(RuntimeError, match="pgvector update failed"):
            await store.update("mem-pg-1", MemoryUpdate(content="failed update"), embedding=[0.0, 1.0])

        assert conn.tx_entered == 1
        assert conn.tx_committed == 0
        assert conn.tx_rolled_back == 1
        assert conn.tx_exceptions == [RuntimeError]
        assert any(m == "fetchrow" and "UPDATE memories" in sql and in_tx for m, sql, _, in_tx in conn.calls)
        assert any(
            m == "execute" and "INSERT INTO memory_embeddings" in sql and in_tx for m, sql, _, in_tx in conn.calls
        )
    finally:
        await ctx.close()


@pytest.mark.asyncio
async def test_pg_update_empty_embedding_missing_row_and_create_retry_conflict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cover PG update(embedding=[]), update() missing row, and create() INSERT 0 0 retry conflict."""
    ctx, conn = await _make_pg_harness(monkeypatch)
    try:
        store = ctx.memory_store
        meta = MemoryMetadata(session_id="session-pg-edge", turn=8)

        # 1. update(..., embedding=[]) deletes stale embeddings inside the same transaction.
        conn.reset_tracking()
        conn.fetchrow_handler = lambda sql, args: (
            _pg_row(str(args[-1]), str(args[0]), meta, "sync:codex") if "UPDATE memories" in sql else None
        )
        updated = await store.update("mem-clear", MemoryUpdate(content="cleared embedding"), embedding=[])
        assert updated is not None
        assert updated.content == "cleared embedding"
        assert conn.tx_entered == 1
        assert conn.tx_committed == 1
        assert conn.tx_rolled_back == 0
        assert any(m == "fetchrow" and "UPDATE memories" in sql and in_tx for m, sql, _, in_tx in conn.calls)
        assert any(
            m == "execute"
            and "DELETE FROM memory_embeddings WHERE memory_id = $1" in sql
            and args == ("mem-clear",)
            and in_tx
            for m, sql, args, in_tx in conn.calls
        )
        assert not any("INSERT INTO memory_embeddings" in sql for _, sql, _, _ in conn.calls)

        # 2. update() returning None when row is None must NOT touch memory_embeddings (non-empty or empty).
        conn.fetchrow_handler = lambda sql, args: None
        for emb in ([0.0, 1.0], []):
            conn.reset_tracking()
            missing = await store.update("mem-missing", MemoryUpdate(content="ghost"), embedding=emb)
            assert missing is None
            assert conn.tx_entered == 1
            assert conn.tx_committed == 1
            assert conn.tx_rolled_back == 0
            assert not any("memory_embeddings" in sql for _, sql, _, _ in conn.calls)

        # 3. create() retry conflict ("INSERT 0 0") skips memory_embeddings insert while still recording seen_turns.
        conn.reset_tracking()
        retry_data = MemoryCreate(
            content="hook retry payload",
            partition_id="mem_hippocampus",
            source="hook:codex-stop",
            metadata=meta,
        )
        conn.execute_handler = lambda sql, args: "INSERT 0 0" if "INSERT INTO memories" in sql else "INSERT 0 1"
        conn.fetchrow_handler = lambda sql, args: (
            _pg_row(str(args[0]), retry_data.content, meta, retry_data.source)
            if "SELECT * FROM memories" in sql
            else None
        )
        created = await store.create(retry_data, [1.0, 0.0])
        assert created.content == "hook retry payload"
        assert conn.tx_entered == 1
        assert conn.tx_committed == 1
        assert conn.tx_rolled_back == 0
        tx_execs = [(sql, args) for m, sql, args, in_tx in conn.calls if m == "execute" and in_tx]
        assert any("INSERT INTO memories" in sql for sql, _ in tx_execs)
        assert any(
            "INSERT INTO seen_turns" in sql and args == ("codex", "session-pg-edge", 8) for sql, args in tx_execs
        )
        assert not any("INSERT INTO memory_embeddings" in sql for _, sql, _, _ in conn.calls)
    finally:
        await ctx.close()

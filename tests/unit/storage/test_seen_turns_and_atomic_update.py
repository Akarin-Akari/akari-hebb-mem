"""Tests for seen_turns deduplication, atomic content+embedding updates, and sqlite-vec delete guards."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

from hebb.agents.consolidation_agent import ConsolidationAgent
from hebb.agents.recall_agent import RecallAgent
from hebb.config.settings import Settings
from hebb.graph.knowledge_graph import KnowledgeGraph
from hebb.models.memory import MemoryCreate, MemoryMetadata, MemoryUpdate
from hebb.retrieval.searcher import MemorySearcher
from hebb.server.routers import memories as memories_router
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


class _FixedEmbedder:
    """Deterministic embedder for sync tests."""

    dimension = 4

    async def embed(self, text: str) -> list[float]:
        return _unit_vec(self.dimension, 0)

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [_unit_vec(self.dimension, 0) for _ in texts]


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
    assert (
        turn_receipt(
            MemoryCreate(
                content="turn zero",
                partition_id="mem_hippocampus",
                source="sync:codex",
                metadata=MemoryMetadata(session_id="sess-1", turn=0),
            )
        )
        == ("codex", "sess-1", 0)
    )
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
    finally:
        await conn.close()


@pytest.mark.asyncio
async def test_sqlite_vec_keyword_mode_delete_guard_with_existing_embeddings(tmp_path: Path) -> None:
    """Switching from embedding_enabled=True to False must not crash on delete() or update()."""
    db_path = str(tmp_path / "switch_mode.db")

    # Step 1: Initialize with embeddings enabled and store a vector-backed memory.
    conn1 = await get_connection(db_path, load_vec=True)
    try:
        await initialize_schema(conn1, embedding_dim=4, create_vec_table=True)
        store1 = SQLiteMemoryStore(conn1)
        mem = await store1.create(
            MemoryCreate(content="embedded fact", partition_id="mem_semantic"),
            embedding=_unit_vec(4, 0),
        )
    finally:
        await conn1.close()

    # Step 2: Reopen in keyword-only mode (load_vec=False, create_vec_table=False).
    conn2 = await get_connection(db_path, load_vec=False)
    try:
        await initialize_schema(conn2, embedding_dim=4, create_vec_table=False)
        store2 = SQLiteMemoryStore(conn2)
        assert await store2.delete(mem.id) is True
        assert await store2.get(mem.id) is None
    finally:
        await conn2.close()

    # Step 3: Fresh keyword-only DB with NO memory_embeddings table also deletes cleanly.
    kw_db_path = str(tmp_path / "keyword_only.db")
    conn3 = await get_connection(kw_db_path, load_vec=False)
    try:
        await initialize_schema(conn3, embedding_dim=4, create_vec_table=False)
        store3 = SQLiteMemoryStore(conn3)
        mem3 = await store3.create(MemoryCreate(content="keyword only fact", partition_id="mem_semantic"))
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
async def test_agent_sync_skips_already_seen_deleted_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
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
    """PG storage mirrors seen_turns migration, receipt creation, has_seen_turn, and atomic update."""
    driver = MagicMock()
    pool = MagicMock()
    driver.create_pool = AsyncMock(return_value=pool)
    pool.close = AsyncMock()
    conn = pool.acquire.return_value.__aenter__.return_value
    conn.transaction = MagicMock()
    conn.execute = AsyncMock(return_value="INSERT 0 1")
    conn.fetch = AsyncMock(return_value=[("codex", "session-pg", 1)])
    monkeypatch.setitem(sys.modules, "asyncpg", driver)

    settings = Settings(storage_type="postgresql", pg_url="postgresql://mock.invalid/test", embedding_dim=2)
    ctx = await create_stores(settings)
    assert any("CREATE TABLE IF NOT EXISTS seen_turns" in call.args[0] for call in conn.execute.await_args_list)

    conn.execute.reset_mock()
    data = MemoryCreate(
        content="pg fixture",
        partition_id="mem_hippocampus",
        source="sync:codex",
        metadata=MemoryMetadata(session_id="session-pg", turn=1),
    )

    async def _fetch_created(sql: str, *args: object) -> dict[str, object] | None:
        if "FROM seen_turns" in sql:
            return {"?column?": 1}
        if "UPDATE memories" in sql:
            return {
                "id": args[-1],
                "partition_id": "mem_hippocampus",
                "content": args[0],
                "importance_score": 5.0,
                "tags": [],
                "metadata": json.dumps(data.metadata.model_dump(exclude_none=True)),
                "source": data.source,
                "created_at": "2026-06-30T00:00:00+00:00",
                "updated_at": "2026-06-30T00:00:01+00:00",
                "last_accessed_at": "2026-06-30T00:00:00+00:00",
                "access_count": 0,
                "expires_at": None,
            }
        insert_args = conn.execute.await_args_list[0].args
        return {
            "id": insert_args[1],
            "partition_id": insert_args[2],
            "content": insert_args[3],
            "importance_score": insert_args[4],
            "tags": insert_args[5],
            "metadata": insert_args[6],
            "source": insert_args[7],
            "created_at": insert_args[8],
            "updated_at": insert_args[9],
            "last_accessed_at": insert_args[10],
            "access_count": 0,
            "expires_at": None,
        }

    conn.fetchrow = AsyncMock(side_effect=_fetch_created)
    store = ctx.memory_store
    created = await store.create(data, [1.0, 0.0])
    assert created.content == "pg fixture"
    assert any("seen_turns" in call.args[0] for call in conn.execute.await_args_list)
    assert await store.has_seen_turn("codex", "session-pg", 1) is True
    assert await store.seen_turns() == {("codex", "session-pg", 1)}

    conn.execute.reset_mock()
    updated = await store.update(created.id, MemoryUpdate(content="pg updated"), embedding=[0.0, 1.0])
    assert updated is not None
    assert updated.content == "pg updated"
    assert any("INSERT INTO memory_embeddings" in call.args[0] for call in conn.execute.await_args_list)
    await ctx.close()

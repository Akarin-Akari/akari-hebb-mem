"""Regression tests for personal recall under heavy engineering activity."""

import pytest
from pydantic import ValidationError

from hebb.models.memory import MemoryCreate, MemoryMetadata, MemoryQuery
from hebb.retrieval.searcher import MemorySearcher


class Embedder:
    calls = 0

    async def embed(self, query):
        self.calls += 1
        return [1.0] + [0.0] * 383


def evidence(project, text, partition="mem_engineering"):
    return MemoryCreate(
        content=text, partition_id=partition, source="engineering", metadata=MemoryMetadata(engineering_project=project)
    )


@pytest.mark.parametrize("partition", ["mem_preference", "mem_semantic", "mem_episodic", "mem_procedural"])
def test_protected_writes(partition):
    with pytest.raises(ValidationError):
        evidence("repo", "pytest", partition)


async def test_personal_and_project_recall(memory_store, partition_store):
    embedder = Embedder()
    searcher = MemorySearcher(memory_store, embedder, graph_expansion_enabled=False)
    vector = [1.0] + [0.0] * 383
    personal = await memory_store.create(
        MemoryCreate(partition_id="mem_preference", content="用户偏好简短回答"), [0.8, 0.6] + [0.0] * 382
    )
    for i in range(80):
        await memory_store.create(evidence("repo", f"pytest 失败 {i}"), vector)
    await memory_store.create(evidence("other", "pytest foreign"), vector)
    for text in ["最近工作压力太大", "写日记，今天调试 pytest 失败很难过", "recent context and user preferences"]:
        result = await searcher.search(MemoryQuery(query=text, strict_recall=True, engineering_project="repo"))
        assert [r.memory.id for r in result.results] == [personal.id]
    for project in [None, "other", "repo"]:
        result = await searcher.search(
            MemoryQuery(query="排查 pytest 失败", strict_recall=True, engineering_project=project)
        )
        assert personal.id in [r.memory.id for r in result.results]
        hits = [r.memory for r in result.results if r.memory.source == "engineering"]
        assert len(hits) == int(bool(project))
        assert all(h.metadata.engineering_project == project for h in hits)
    assert embedder.calls == 6


@pytest.mark.parametrize(
    ("text", "slots"),
    [
        ("今天想聊聊之前的工作经历", (10, 0, 0)),
        ("我喜欢什么样的代码风格？", (10, 0, 0)),
        ("Python 的依赖管理", (3, 5, 2)),
        ("排查 pytest 报错", (2, 2, 6)),
        ("这个项目上次修改过哪些文件", (1, 1, 8)),
    ],
)
def test_intent(text, slots):
    from hebb.retrieval.domains import recall_budget

    assert recall_budget(text) == slots


async def test_budget_before_and_after_rerank(memory_store, partition_store):
    class Ranker:
        top_n = 10
        calls = 0

        async def score(self, query, candidates):
            self.calls += 1
            assert len(candidates) == 10
            assert sum("file" in row for row in candidates) == 6
            return [0.95 if "file" in row else 0.8 for row in candidates]

    ranker = Ranker()
    searcher = MemorySearcher(memory_store, Embedder(), reranker=ranker, graph_expansion_enabled=False)
    for i in range(24):
        if i < 20:
            data = evidence("repo", f"pytest file {i}")
        else:
            partition = ("mem_preference", "mem_episodic", "mem_procedural", "mem_procedural")[i - 20]
            data = MemoryCreate(content=f"pytest rule {i}", partition_id=partition)
        vector = [0.0] * 384
        vector[i + 1] = 1.0
        await memory_store.create(data, vector)
    response = await searcher.search(
        MemoryQuery(query="pytest", top_k=20, strict_recall=True, engineering_project="repo")
    )
    assert len(response.results) == 10 and ranker.calls == 1
    assert sum(r.memory.source == "engineering" for r in response.results) == 6
    assert sum(r.memory.partition_id == "mem_procedural" for r in response.results) == 2


async def test_legacy_migration(db, memory_store, partition_store):
    from hebb.storage.migrations import initialize_schema

    vector = await Embedder().embed("pytest")
    for old, new in [("mem_hippocampus", "mem_engineering_pending"), ("mem_procedural", "mem_engineering")]:
        entry = await memory_store.create(evidence("repo", "pytest", new), vector)
        plain = await memory_store.create(MemoryCreate(content="manual", partition_id=old), vector)
        for table, key in [("memories", "id"), ("memory_embeddings", "memory_id"), ("memory_fts", "memory_id")]:
            await db.execute(f"UPDATE {table} SET partition_id=? WHERE {key}=?", (old, entry.id))
        await db.commit()
        await initialize_schema(db)
        await initialize_schema(db)
        assert (await memory_store.get(plain.id)).partition_id == old
        assert (await memory_store.get(entry.id)).partition_id == new
        assert (await memory_store.search_by_vector(vector, partition_ids=[new]))[0][0].id == entry.id
        assert (await memory_store.search_by_keyword("pytest", partition_ids=[new]))[0][0].id == entry.id


async def test_ten_thousand_engineering_memories_preserve_personal_recall(db, memory_store, partition_store):
    import struct

    vector = [0.8, 0.6] + [0.0] * 382
    searcher = MemorySearcher(memory_store, Embedder(), graph_expansion_enabled=False)
    for partition, text in [
        ("mem_preference", "简洁回答"),
        ("mem_episodic", "过去工作经历"),
        ("mem_semantic", "常用称呼"),
    ]:
        await memory_store.create(MemoryCreate(partition_id=partition, content=text), vector)

    async def snapshot():
        data = []
        for prompt in ("我的偏好", "上次工作经历", "我喜欢的称呼"):
            result = await searcher.search(MemoryQuery(query=prompt, strict_recall=True, engineering_project="repo"))
            assert len(result.results) == 3
            data.append([h.memory.id for h in result.results])
        return data

    baseline = await snapshot()
    blob = struct.pack("384f", *await Embedder().embed("pytest"))
    ids = [(f"e{i}",) for i in range(10000)]
    await db.executemany(
        """INSERT INTO memories(id,partition_id,content,source,metadata)
        VALUES (?, 'mem_engineering','pytest error','engineering','{"engineering_project":"repo"}')""",
        ids,
    )
    await db.executemany("INSERT INTO memory_fts VALUES (?, 'mem_engineering','pytest error')", ids)
    await db.executemany("INSERT INTO memory_embeddings VALUES (?, 'mem_engineering',?)", [(i, blob) for (i,) in ids])
    await db.commit()
    assert await snapshot() == baseline


def test_independent_retention(settings):
    from hebb.constants import WORKING_PARTITIONS
    from hebb.scheduler.forgetting_job import resolve_forgetting_params

    assert "mem_engineering_pending" in WORKING_PARTITIONS
    assert resolve_forgetting_params("mem_engineering", settings).half_life_days == 30
    assert resolve_forgetting_params("mem_procedural", settings).half_life_days == 90
    assert resolve_forgetting_params("mem_preference", settings).half_life_days == 180


async def test_same_session_evidence_cannot_leak_through_related_or_be_strengthened(
    memory_store, partition_store, settings
):
    from hebb.server.routers.search import search_memories

    embedder = Embedder()
    searcher = MemorySearcher(memory_store, embedder, graph_expansion_enabled=False)
    vector = await embedder.embed("pytest")
    await memory_store.create(
        MemoryCreate(content="pytest personal notes", metadata=MemoryMetadata(session_id="s", turn=1)),
        vector,
    )
    data = evidence("repo", "pytest private trace", "mem_engineering_pending")
    data.metadata.session_id = "s"
    data.metadata.turn = 2
    engineering = await memory_store.create(data, vector)
    response = await search_memories(
        MemoryQuery(query="pytest 日记", engineering_project="repo", next_turns=1, strict_recall=True, min_score=0),
        searcher=searcher,
        settings=settings,
        store=memory_store,
    )
    assert [r.memory.content for r in response.results] == ["pytest personal notes"]
    assert not response.related
    assert (await memory_store.get(engineering.id)).access_count == 0

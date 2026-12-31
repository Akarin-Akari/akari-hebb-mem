"""Integration tests for opt-in cross-store search (`include_knowledge`)."""

from __future__ import annotations

import asyncio
import json
import random
import threading
import time
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from hebb.config.settings import Settings
from hebb.mcp import server as mcp_server
from hebb.models.memory import Memory, MemoryQuery, MemorySearchResult, SearchResponse
from hebb.server.routers import search as search_router


class _MockEmbedder:
    """Deterministic lightweight embedder for FastAPI TestClient tests."""

    @property
    def dimension(self) -> int:
        return 384

    async def embed(self, text: str) -> list[float]:
        rng = random.Random(hash(text) % (2**31))
        return [rng.gauss(0, 1) for _ in range(384)]

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [await self.embed(t) for t in texts]


async def _mock_create_embedder(settings: Settings) -> _MockEmbedder:
    return _MockEmbedder()


def _make_hebb_result(
    mem_id: str,
    content: str,
    *,
    score: float = 0.9,
    partition_id: str = "mem_semantic",
    tags: list[str] | None = None,
) -> MemorySearchResult:
    return MemorySearchResult(
        memory=Memory(
            id=mem_id,
            partition_id=partition_id,
            content=content,
            tags=list(tags or []),
        ),
        score=score,
        recency_score=0.8,
        importance_score_normalized=0.5,
        relevance_score=score,
    )


def _make_kb_candidate(
    raw_id: int | str,
    content: str,
    *,
    score: float = 0.85,
    tags: list[str] | None = None,
    project: str = "personal",
) -> dict[str, Any]:
    return {
        "score": score,
        "relevance_score": score,
        "source": "akari_mem",
        "memory": {
            "id": f"akari:{raw_id}",
            "partition_id": "akari_mem",
            "content": content,
            "tags": list(tags or ["kb"]),
            "project": project,
        },
    }


@pytest.fixture(autouse=True)
def isolated_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Isolate HEBB_HOME to tmp_path so audit logs never write to the live user workspace."""
    monkeypatch.setenv("HEBB_HOME", str(tmp_path))


@pytest.fixture
def api_client(tmp_path: Path):
    """Create an isolated FastAPI TestClient without touching any running service."""
    config_path = tmp_path / "hebb.json"
    config_path.write_text(
        json.dumps(
            {
                "port": 8321,
                "rerank_enabled": False,
                "excluded_knowledge_projects": ["secret-project"],
                "federated_timeout_seconds": 1.5,
            }
        ),
        encoding="utf-8",
    )

    with (
        patch("hebb.config.loader.find_config_file", return_value=config_path),
        patch("hebb.server.app.create_embedder", side_effect=_mock_create_embedder),
    ):
        from hebb.server.app import create_app

        app = create_app()
        with TestClient(app) as client:
            yield client


def test_memory_query_defaults_include_knowledge_false() -> None:
    default_query = MemoryQuery(query="deployment checklist")
    assert default_query.include_knowledge is False

    opt_in_query = MemoryQuery(query="deployment checklist", include_knowledge=True)
    assert opt_in_query.include_knowledge is True


@pytest.mark.asyncio
async def test_search_router_calls_sidecar_only_when_include_knowledge_true(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hebb_hit = _make_hebb_result("hebb-1", "Hebb session note about FastAPI", score=0.92)
    related_mem = Memory(id="hebb-rel-1", partition_id="mem_semantic", content="Related turn")
    searcher = AsyncMock()
    searcher.search.return_value = SearchResponse(results=[hebb_hit], related=[related_mem])
    store = AsyncMock()
    settings = Settings(
        excluded_knowledge_projects=["private-repo"],
        federated_timeout_seconds=1.25,
    )

    sidecar_calls: list[dict[str, Any]] = []

    def fake_sidecar(
        query: str,
        *,
        settings: Settings,
        limit: int = 5,
        exclude_projects: tuple[str, ...] = (),
        timeout: float = 2.5,
    ) -> list[dict[str, Any]]:
        sidecar_calls.append(
            {
                "query": query,
                "settings": settings,
                "limit": limit,
                "exclude_projects": tuple(exclude_projects),
                "timeout": timeout,
            }
        )
        return [
            _make_kb_candidate(42, "Knowledge note about FastAPI architecture", score=0.88, tags=["arch"]),
        ]

    monkeypatch.setattr(search_router, "search_knowledge_sidecar", fake_sidecar)

    # 1. Default include_knowledge=False -> zero sidecar calls, Hebb response untouched.
    resp_default = await search_router.search_memories(
        query=MemoryQuery(query="FastAPI", top_k=4),
        searcher=searcher,
        settings=settings,
        store=store,
    )
    assert sidecar_calls == []
    assert [r.memory.id for r in resp_default.results] == ["hebb-1"]
    assert [m.id for m in resp_default.related] == ["hebb-rel-1"]

    # 2. Opt-in include_knowledge=True -> calls sidecar with configured exclusions & timeout, merges results.
    resp_federated = await search_router.search_memories(
        query=MemoryQuery(query="FastAPI", top_k=4, include_knowledge=True),
        searcher=searcher,
        settings=settings,
        store=store,
    )
    assert len(sidecar_calls) == 1
    assert sidecar_calls[0]["query"] == "FastAPI"
    assert sidecar_calls[0]["limit"] == 4
    assert "private-repo" in sidecar_calls[0]["exclude_projects"]
    assert sidecar_calls[0]["timeout"] == 1.25

    assert [r.memory.id for r in resp_federated.results] == ["hebb-1", "akari:42"]
    kb_result = resp_federated.results[1]
    assert isinstance(kb_result, MemorySearchResult)
    assert kb_result.memory.partition_id == "akari_mem"
    assert kb_result.memory.content == "Knowledge note about FastAPI architecture"
    assert kb_result.memory.tags == ["arch"]
    assert kb_result.score == pytest.approx(0.88)
    assert [m.id for m in resp_federated.related] == ["hebb-rel-1"]


def test_search_api_post_include_knowledge_false_vs_true(
    api_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    create_resp = api_client.post(
        "/api/v1/memories",
        json={"content": "Python FastAPI router note", "tags": ["python"]},
    )
    assert create_resp.status_code == 201
    created_id = create_resp.json()["id"]

    sidecar_calls: list[dict[str, Any]] = []

    def fake_sidecar(
        query: str,
        *,
        settings: Settings,
        limit: int = 5,
        exclude_projects: tuple[str, ...] = (),
        timeout: float = 2.5,
    ) -> list[dict[str, Any]]:
        sidecar_calls.append({"query": query, "limit": limit, "exclude_projects": tuple(exclude_projects)})
        return [
            _make_kb_candidate(
                7,
                "Akari KB guide on FastAPI dependencies",
                score=0.87,
                tags=["fastapi", "kb"],
                project="career",
            )
        ]

    monkeypatch.setattr(search_router, "search_knowledge_sidecar", fake_sidecar)

    # Default (include_knowledge omitted -> False): zero sidecar calls.
    resp_default = api_client.post("/api/v1/search", json={"query": "FastAPI", "top_k": 5})
    assert resp_default.status_code == 200
    assert sidecar_calls == []
    default_ids = [item["memory"]["id"] for item in resp_default.json()["results"]]
    assert created_id in default_ids
    assert "akari:7" not in default_ids

    # Explicit include_knowledge=True: merges Hebb + akari_mem results and respects excluded projects.
    resp_opt_in = api_client.post(
        "/api/v1/search",
        json={"query": "FastAPI", "top_k": 5, "include_knowledge": True, "strict_recall": True, "min_score": 0.0},
    )
    assert resp_opt_in.status_code == 200
    assert len(sidecar_calls) == 1
    assert "secret-project" in sidecar_calls[0]["exclude_projects"]

    results = resp_opt_in.json()["results"]
    by_id = {item["memory"]["id"]: item for item in results}
    assert created_id in by_id
    assert "akari:7" in by_id
    assert by_id["akari:7"]["memory"]["partition_id"] == "akari_mem"
    assert by_id["akari:7"]["memory"]["tags"] == ["fastapi", "kb"]

    # Confirm real Hebb memory was strengthened without breaking on akari:7 virtual ID.
    listed = api_client.get("/api/v1/memories").json()["items"]
    hebb_item = next(m for m in listed if m["id"] == created_id)
    assert hebb_item["access_count"] >= 1


@pytest.mark.asyncio
async def test_update_access_batch_skips_akari_mem_virtual_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hebb_hits = [
        _make_hebb_result("hebb-a", "Hebb memory alpha", score=0.95),
        _make_hebb_result("hebb-b", "Hebb memory beta", score=0.80),
    ]
    searcher = AsyncMock()
    searcher.search.return_value = SearchResponse(results=hebb_hits, related=[])
    store = AsyncMock()
    settings = Settings(recall_strengthening_enabled=True)

    monkeypatch.setattr(
        search_router,
        "search_knowledge_sidecar",
        lambda *_args, **_kwargs: [
            _make_kb_candidate(101, "Sidecar memory one", score=0.91),
            _make_kb_candidate(102, "Sidecar memory two", score=0.85),
        ],
    )

    resp = await search_router.search_memories(
        query=MemoryQuery(query="alpha", top_k=6, strict_recall=True, include_knowledge=True),
        searcher=searcher,
        settings=settings,
        store=store,
    )
    returned_ids = [r.memory.id for r in resp.results]
    assert set(returned_ids) == {"hebb-a", "hebb-b", "akari:101", "akari:102"}
    store.update_access_batch.assert_awaited_once_with(["hebb-a", "hebb-b"])

    # When only akari_mem hits survive, update_access_batch must not be called at all.
    store_kb_only = AsyncMock()
    searcher_empty = AsyncMock()
    searcher_empty.search.return_value = SearchResponse(results=[], related=[])
    resp_kb_only = await search_router.search_memories(
        query=MemoryQuery(query="alpha", top_k=4, strict_recall=True, include_knowledge=True),
        searcher=searcher_empty,
        settings=settings,
        store=store_kb_only,
    )
    assert [r.memory.id for r in resp_kb_only.results] == ["akari:101", "akari:102"]
    store_kb_only.update_access_batch.assert_not_called()


@pytest.mark.asyncio
async def test_search_router_sidecar_failure_and_timeout_degrade_gracefully(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hebb_hit = _make_hebb_result("hebb-safe", "Primary Hebb hit survives", score=0.93)
    searcher = AsyncMock()
    searcher.search.return_value = SearchResponse(results=[hebb_hit], related=[])
    store = AsyncMock()

    # 1. Sidecar exception -> graceful degradation to Hebb hits.
    def failing_sidecar(*_args: Any, **_kwargs: Any) -> list[dict[str, Any]]:
        raise RuntimeError("sidecar crashed")

    monkeypatch.setattr(search_router, "search_knowledge_sidecar", failing_sidecar)
    resp_err = await search_router.search_memories(
        query=MemoryQuery(query="resilience", top_k=5, include_knowledge=True),
        searcher=searcher,
        settings=Settings(federated_timeout_seconds=1.0),
        store=store,
    )
    assert [r.memory.id for r in resp_err.results] == ["hebb-safe"]

    # 2. Sidecar timeout -> returns promptly with Hebb hits intact.
    release = threading.Event()

    def slow_sidecar(*_args: Any, **_kwargs: Any) -> list[dict[str, Any]]:
        release.wait(timeout=2.0)
        return [_make_kb_candidate(999, "Too late", score=0.99)]

    monkeypatch.setattr(search_router, "search_knowledge_sidecar", slow_sidecar)
    try:
        t0 = time.monotonic()
        resp_timeout = await search_router.search_memories(
            query=MemoryQuery(query="resilience", top_k=5, include_knowledge=True),
            searcher=searcher,
            settings=Settings(federated_timeout_seconds=0.05),
            store=store,
        )
        elapsed = time.monotonic() - t0
    finally:
        release.set()

    assert elapsed < 0.6
    assert [r.memory.id for r in resp_timeout.results] == ["hebb-safe"]


@pytest.mark.asyncio
async def test_excluded_knowledge_projects_runs_in_worker_thread_and_degrades_gracefully(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hebb_hit = _make_hebb_result("hebb-primary", "Primary Hebb hit survives exclusion errors", score=0.91)
    searcher = AsyncMock()
    searcher.search.return_value = SearchResponse(results=[hebb_hit], related=[])
    store = AsyncMock()

    loop_thread_id = threading.get_ident()
    observed_thread_ids: list[int] = []

    def tracking_exclusions(settings: Settings, cwd: Any = None) -> tuple[str, ...]:
        observed_thread_ids.append(threading.get_ident())
        return ("excluded-repo",)

    monkeypatch.setattr(search_router, "excluded_knowledge_projects", tracking_exclusions)
    monkeypatch.setattr(
        search_router,
        "search_knowledge_sidecar",
        lambda *_args, **_kwargs: [_make_kb_candidate(12, "Worker thread KB hit", score=0.84)],
    )
    resp_ok = await search_router.search_memories(
        query=MemoryQuery(query="worker-thread", top_k=4, include_knowledge=True),
        searcher=searcher,
        settings=Settings(federated_timeout_seconds=1.0),
        store=store,
    )
    assert len(observed_thread_ids) == 1
    assert observed_thread_ids[0] != loop_thread_id
    assert [r.memory.id for r in resp_ok.results] == ["hebb-primary", "akari:12"]

    # Audit log must be written inside the isolated HEBB_HOME tmp_path, never the live workspace.
    audit_file = tmp_path / "logs" / "search_audit.jsonl"
    assert audit_file.exists()
    assert "worker-thread" in audit_file.read_text(encoding="utf-8")

    # 1. OSError (e.g. symlink loop during Path.resolve) degrades gracefully to Hebb results.
    def failing_exclusions(settings: Settings, cwd: Any = None) -> tuple[str, ...]:
        raise OSError("symlink loop")

    monkeypatch.setattr(search_router, "excluded_knowledge_projects", failing_exclusions)
    resp_err = await search_router.search_memories(
        query=MemoryQuery(query="symlink-error", top_k=4, include_knowledge=True),
        searcher=searcher,
        settings=Settings(federated_timeout_seconds=1.0),
        store=store,
    )
    assert [r.memory.id for r in resp_err.results] == ["hebb-primary"]

    # 2. Slow exclusion scan obeys federated_timeout_seconds and degrades gracefully.
    release = threading.Event()

    def slow_exclusions(settings: Settings, cwd: Any = None) -> tuple[str, ...]:
        release.wait(timeout=2.0)
        return ()

    monkeypatch.setattr(search_router, "excluded_knowledge_projects", slow_exclusions)
    try:
        t0 = time.monotonic()
        resp_timeout = await search_router.search_memories(
            query=MemoryQuery(query="slow-exclusions", top_k=4, include_knowledge=True),
            searcher=searcher,
            settings=Settings(federated_timeout_seconds=0.05),
            store=store,
        )
        elapsed = time.monotonic() - t0
    finally:
        release.set()

    assert elapsed < 0.6
    assert [r.memory.id for r in resp_timeout.results] == ["hebb-primary"]


@pytest.mark.asyncio
async def test_strict_recall_filters_low_score_sidecar_noise(monkeypatch: pytest.MonkeyPatch) -> None:
    """When strict_recall=True, irrelevant KB hits (e.g. 1.6e-5) must be dropped by final_min_score."""
    hebb_hit = _make_hebb_result("hebb-tea", "日常喝乌龙茶和白茶", score=0.88)
    searcher = AsyncMock()
    searcher.search.return_value = SearchResponse(results=[hebb_hit], related=[])
    store = AsyncMock()
    settings = Settings(recall_final_min_score=0.40)

    monkeypatch.setattr(
        search_router,
        "search_knowledge_sidecar",
        lambda *_a, **_k: [
            _make_kb_candidate(1, "相关知识库条目", score=0.8994),
            _make_kb_candidate(2, "无关 Doris 规格", score=1.6e-5),
            _make_kb_candidate(5, "无关 4474 字白皮书", score=0.0002),
        ],
    )

    resp = await search_router.search_memories(
        query=MemoryQuery(query="茶", top_k=5, strict_recall=True, include_knowledge=True),
        searcher=searcher,
        settings=settings,
        store=store,
    )
    returned_ids = [r.memory.id for r in resp.results]
    assert "hebb-tea" in returned_ids
    assert "akari:1" in returned_ids
    assert "akari:2" not in returned_ids
    assert "akari:5" not in returned_ids


@pytest.mark.asyncio
async def test_search_router_merges_with_fair_quota_backfill_and_dedup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hebb_hits = [
        _make_hebb_result("h1", "Hebb hit 1", score=0.99),
        _make_hebb_result("h2", "Hebb hit 2", score=0.98),
        _make_hebb_result("h3", "Hebb hit 3", score=0.97),
        _make_hebb_result("h4", "Hebb hit 4", score=0.96),
    ]
    searcher = AsyncMock()
    searcher.search.return_value = SearchResponse(results=hebb_hits, related=[])
    store = AsyncMock()
    settings = Settings()

    # Fair quota prevents Hebb monopoly when top_k=4 (2 Hebb + 2 KB).
    monkeypatch.setattr(
        search_router,
        "search_knowledge_sidecar",
        lambda *_args, **_kwargs: [
            _make_kb_candidate(1, "KB hit 1", score=0.65),
            _make_kb_candidate(2, "KB hit 2", score=0.60),
            _make_kb_candidate(3, "KB hit 3", score=0.55),
        ],
    )
    resp_quota = await search_router.search_memories(
        query=MemoryQuery(query="fairness", top_k=4, include_knowledge=True),
        searcher=searcher,
        settings=settings,
        store=store,
    )
    assert [r.memory.id for r in resp_quota.results] == ["h1", "h2", "akari:1", "akari:2"]

    # Backfill fills remaining slots from Hebb when sidecar returns fewer items than quota.
    monkeypatch.setattr(
        search_router,
        "search_knowledge_sidecar",
        lambda *_args, **_kwargs: [_make_kb_candidate(1, "KB hit 1", score=0.65)],
    )
    resp_backfill = await search_router.search_memories(
        query=MemoryQuery(query="fairness", top_k=4, include_knowledge=True),
        searcher=searcher,
        settings=settings,
        store=store,
    )
    assert [r.memory.id for r in resp_backfill.results] == ["h1", "h2", "h3", "akari:1"]

    # Cross-source deduplication keeps the higher-scored copy across Hebb and akari_mem.
    dup_searcher = AsyncMock()
    dup_searcher.search.return_value = SearchResponse(
        results=[_make_hebb_result("h-dup", "Shared deployment note", score=0.70)],
        related=[],
    )
    monkeypatch.setattr(
        search_router,
        "search_knowledge_sidecar",
        lambda *_args, **_kwargs: [_make_kb_candidate(88, "Shared   deployment note", score=0.92)],
    )
    resp_dedup = await search_router.search_memories(
        query=MemoryQuery(query="deployment", top_k=4, include_knowledge=True),
        searcher=dup_searcher,
        settings=settings,
        store=store,
    )
    assert [r.memory.id for r in resp_dedup.results] == ["akari:88"]
    assert resp_dedup.results[0].score == pytest.approx(0.92)


@pytest.mark.asyncio
async def test_mcp_search_memory_forwards_include_knowledge_and_keeps_all_four_tools(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    tools = await mcp_server.mcp.list_tools()
    tool_by_name = {tool.name: tool for tool in tools}
    assert set(tool_by_name) == {"write_memory", "search_memory", "consolidate", "ingest_conversation"}

    search_schema = tool_by_name["search_memory"].inputSchema
    assert search_schema.get("additionalProperties") is not False
    assert "query" in search_schema["properties"]
    assert "top_k" in search_schema["properties"]
    assert "include_knowledge" in search_schema["properties"]
    assert search_schema["properties"]["include_knowledge"].get("default") is False

    posted_payloads: list[dict[str, Any]] = []

    mock_resp = MagicMock()
    mock_resp.raise_for_status = MagicMock()
    mock_resp.json.return_value = {
        "results": [
            {
                "score": 0.88,
                "memory": {
                    "id": "akari:7",
                    "partition_id": "akari_mem",
                    "content": "Federated knowledge snippet",
                    "tags": ["kb"],
                },
            }
        ],
        "related": [],
    }

    mock_client = AsyncMock()

    async def fake_post(url: str, *, json: dict[str, Any]) -> MagicMock:
        posted_payloads.append({"url": url, "json": json})
        return mock_resp

    mock_client.post = AsyncMock(side_effect=fake_post)
    mock_client.__aenter__.return_value = mock_client
    mock_client.__aexit__.return_value = None

    monkeypatch.setattr(mcp_server, "_http_client", lambda timeout=60.0: mock_client)
    monkeypatch.setattr(mcp_server, "_base_url", lambda: "http://127.0.0.1:8321")

    # Default call: include_knowledge defaults to False.
    await mcp_server.search_memory("test query", top_k=3)
    assert posted_payloads[0]["url"] == "http://127.0.0.1:8321/api/v1/search"
    assert posted_payloads[0]["json"] == {
        "query": "test query",
        "top_k": 3,
        "strict_recall": True,
        "include_knowledge": False,
    }

    # Opt-in call: include_knowledge=True forwarded and akari_mem result rendered.
    rendered = await mcp_server.search_memory("test query", top_k=5, include_knowledge=True)
    assert posted_payloads[1]["json"] == {
        "query": "test query",
        "top_k": 5,
        "strict_recall": True,
        "include_knowledge": True,
    }
    assert "[akari_mem] score=0.88 tags=[kb]" in rendered
    assert "Federated knowledge snippet" in rendered


@pytest.mark.asyncio
async def test_search_router_sequences_shared_sidecar_to_avoid_gpu_lock_starvation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When Hebb delegates embedding/rerank to the sidecar, run Hebb search before /deep."""
    order: list[str] = []

    async def slow_hebb_search(_query: MemoryQuery) -> SearchResponse:
        order.append("hebb_start")
        await asyncio.sleep(0.03)
        order.append("hebb_end")
        return SearchResponse(results=[_make_hebb_result("hebb-1", "Hebb hit", score=0.90)], related=[])

    searcher = AsyncMock()
    searcher.search.side_effect = slow_hebb_search
    store = AsyncMock()

    def tracking_sidecar(*_args: Any, **_kwargs: Any) -> list[dict[str, Any]]:
        order.append("sidecar_start")
        return [_make_kb_candidate(1, "Sidecar hit", score=0.95)]

    monkeypatch.setattr(search_router, "search_knowledge_sidecar", tracking_sidecar)

    settings_shared = Settings(
        embedding_provider="knowledge",
        rerank_provider="knowledge",
        federated_timeout_seconds=1.0,
    )
    resp = await search_router.search_memories(
        query=MemoryQuery(query="shared sidecar", top_k=4, include_knowledge=True),
        searcher=searcher,
        settings=settings_shared,
        store=store,
    )
    assert order == ["hebb_start", "hebb_end", "sidecar_start"]
    assert {r.memory.id for r in resp.results} == {"hebb-1", "akari:1"}

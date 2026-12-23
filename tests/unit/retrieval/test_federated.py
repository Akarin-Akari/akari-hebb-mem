"""Unit tests for unified direct-sidecar federated retrieval."""

from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import httpx
import pytest

from akari_mem.tokenizer import tokenize_for_fts
from hebb.config.settings import Settings
from hebb.config.tracking import project_key
from hebb.retrieval.federated import (
    excluded_knowledge_projects,
    federated_recall,
    merge_federated_candidates,
    search_knowledge_sidecar,
)


def _create_tokenized_kb_db(db_path: Path, rows: list[tuple[int, str, str, str, str]]) -> None:
    """Create a read-ready akari-mem SQLite DB with jieba-tokenized FTS5 rows."""
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            "CREATE TABLE memories ("
            "id INTEGER PRIMARY KEY, title TEXT NOT NULL, text TEXT NOT NULL, "
            "tags TEXT DEFAULT '', project TEXT DEFAULT '', source TEXT DEFAULT 'manual', "
            "created_at TEXT DEFAULT '', updated_at TEXT DEFAULT '')"
        )
        conn.execute(
            "CREATE VIRTUAL TABLE memories_fts USING fts5(title, text, tags, content='memories', content_rowid='id')"
        )
        for mid, title, text, tags, project in rows:
            conn.execute(
                "INSERT INTO memories (id, title, text, tags, project) VALUES (?, ?, ?, ?, ?)",
                (mid, title, text, tags, project),
            )
            conn.execute(
                "INSERT INTO memories_fts (rowid, title, text, tags) VALUES (?, ?, ?, ?)",
                (mid, tokenize_for_fts(title), tokenize_for_fts(text), tags),
            )
        conn.commit()
    finally:
        conn.close()


def test_settings_federated_defaults() -> None:
    settings = Settings()
    assert settings.excluded_knowledge_projects == []
    assert settings.federated_timeout_seconds == 2.5


def test_personal_projects_remain_visible_while_explicit_exclusions_are_filtered(tmp_path: Path) -> None:
    denied_repo = tmp_path / "denied-repo"
    (denied_repo / ".git").mkdir(parents=True)

    db_path = tmp_path / "akari-mem.db"
    _create_tokenized_kb_db(
        db_path,
        [
            (1, "通用个人笔记", "关于年度计划与复盘清单", "personal", ""),
            (2, "法务维权资料", "关于年度计划中的法律咨询清单", "legal", "legal"),
            (3, "职业发展规划", "关于年度计划中的职业转型清单", "career", "career"),
            (4, "私密项目记录", "关于年度计划中的机密事项清单", "secret", "secret-proj"),
            (5, "禁止工程仓库笔记", "关于年度计划中的受限工程清单", "eng", "denied-repo"),
        ],
    )

    settings = Settings(
        akari_mem_url="http://127.0.0.1:59999",
        akari_mem_db_path=str(db_path),
        excluded_knowledge_projects=["Secret-Proj"],
        engineering_denylist=[str(denied_repo)],
    )

    excluded = excluded_knowledge_projects(settings)
    assert "Secret-Proj" in excluded
    assert "denied-repo" in excluded
    assert project_key(denied_repo) in excluded
    assert "" not in excluded
    assert "legal" not in excluded
    assert "career" not in excluded

    hits = search_knowledge_sidecar(
        "年度计划 清单",
        settings=settings,
        limit=10,
        exclude_projects=excluded,
        timeout=0.2,
    )
    returned_projects = {h["memory"]["project"] for h in hits}
    assert "" in returned_projects
    assert "legal" in returned_projects
    assert "career" in returned_projects
    assert "secret-proj" not in returned_projects
    assert "denied-repo" not in returned_projects
    assert not list(tmp_path.rglob("*.npz"))


def test_merge_federated_candidates_interleaves_and_deduplicates() -> None:
    hebb_hits = [
        {"score": 0.9, "relevance_score": 0.9, "memory": {"content": "same content", "partition_id": "mem_semantic"}},
        {"score": 0.8, "relevance_score": 0.8, "memory": {"content": "hebb unique", "partition_id": "mem_semantic"}},
    ]
    kb_hits = [
        {"score": 0.95, "relevance_score": 0.95, "memory": {"content": "same content", "partition_id": "akari_mem"}},
        {"score": 0.85, "relevance_score": 0.85, "memory": {"content": "kb unique", "partition_id": "akari_mem"}},
    ]

    merged = merge_federated_candidates(hebb_hits, kb_hits, max_total=4, per_source_quota=2)
    contents = [m["memory"]["content"] for m in merged]
    assert contents == ["same content", "kb unique", "hebb unique"]
    assert merged[0]["score"] == 0.95


def test_merge_federated_candidates_quota_backfill_and_80char_fingerprint() -> None:
    # Prevent single-source monopoly when one side has higher scores
    hebb_hits = [
        {"score": 0.99, "memory": {"content": "hebb 1"}},
        {"score": 0.98, "memory": {"content": "hebb 2"}},
        {"score": 0.97, "memory": {"content": "hebb 3"}},
        {"score": 0.96, "memory": {"content": "hebb 4"}},
    ]
    kb_hits = [
        {"score": 0.55, "memory": {"content": "kb 1"}},
        {"score": 0.50, "memory": {"content": "kb 2"}},
        {"score": 0.45, "memory": {"content": "kb 3"}},
    ]
    merged = merge_federated_candidates(hebb_hits, kb_hits, max_total=4, per_source_quota=2)
    assert [m["memory"]["content"] for m in merged] == ["hebb 1", "hebb 2", "kb 1", "kb 2"]

    # Backfill when kb has fewer items than its quota
    backfilled = merge_federated_candidates(hebb_hits, kb_hits[:1], max_total=4, per_source_quota=2)
    assert [m["memory"]["content"] for m in backfilled] == ["hebb 1", "hebb 2", "hebb 3", "kb 1"]

    # Deduplicate on normalized (whitespace-stripped, lowercased) first 80 chars
    prefix = "A" * 80
    dup_hebb = [{"score": 0.7, "memory": {"content": f"  {prefix[:40]} \n {prefix[40:]} tail-one"}}]
    dup_kb = [{"score": 0.8, "memory": {"content": f"{prefix.lower()} tail-two"}}]
    deduped = merge_federated_candidates(dup_hebb, dup_kb, max_total=4, per_source_quota=2)
    assert len(deduped) == 1
    assert deduped[0]["score"] == 0.8

    assert merge_federated_candidates(hebb_hits, kb_hits, max_total=0, per_source_quota=2) == []


def test_excluded_knowledge_projects_denylist_parent_cwd_and_worktree(tmp_path: Path) -> None:
    denied_parent = tmp_path / "work-denied"
    direct_child_repo = denied_parent / "child-repo"
    (direct_child_repo / ".git").mkdir(parents=True)
    nested_repo = denied_parent / "group" / "nested-repo"
    (nested_repo / ".git").mkdir(parents=True)

    # Non-repo personal folder under denied parent must NOT be auto-excluded as a repo
    non_repo_dir = denied_parent / "legal"
    non_repo_dir.mkdir(parents=True)

    # Linked worktree outside denied_parent pointing into denied_parent
    linked_wt = tmp_path / "external-wt"
    linked_wt.mkdir()
    wt_gitdir = direct_child_repo / ".git" / "worktrees" / "external-wt"
    wt_gitdir.mkdir(parents=True)
    (linked_wt / ".git").write_text(f"gitdir: {wt_gitdir}\n", encoding="utf-8")

    # Unrelated personal cwd
    personal_dir = tmp_path / "career"
    personal_dir.mkdir()

    settings = Settings(
        excluded_knowledge_projects=["explicit-one"],
        engineering_denylist=[str(denied_parent)],
    )

    excl_default = excluded_knowledge_projects(settings, cwd=personal_dir)
    assert "explicit-one" in excl_default
    assert "child-repo" in excl_default
    assert project_key(direct_child_repo) in excl_default
    assert "legal" not in excl_default
    assert "career" not in excl_default
    assert "" not in excl_default

    excl_nested = excluded_knowledge_projects(settings, cwd=nested_repo / "sub")
    assert "nested-repo" in excl_nested
    assert project_key(nested_repo) in excl_nested

    excl_wt = excluded_knowledge_projects(settings, cwd=linked_wt)
    assert "external-wt" in excl_wt
    assert project_key(linked_wt) in excl_wt


def test_search_knowledge_sidecar_http_happy_path_and_query_params(tmp_path: Path) -> None:
    settings = Settings(
        akari_mem_url="http://127.0.0.1:37801/",
        akari_mem_db_path=str(tmp_path / "missing.db"),
    )

    fake_response = MagicMock()
    fake_response.status_code = 200
    fake_response.json.return_value = [
        {
            "id": 42,
            "title": "Architecture Note",
            "text": "Use direct /deep search",
            "tags": "arch, federated",
            "project": "career",
            "rerank_score": 0.91,
        }
    ]
    fake_client = MagicMock()
    fake_client.__enter__.return_value = fake_client
    fake_client.__exit__.return_value = False
    fake_client.get.return_value = fake_response

    with patch("hebb.retrieval.federated.httpx.Client", return_value=fake_client) as mock_cls:
        hits = search_knowledge_sidecar(
            "direct search",
            settings=settings,
            limit=5,
            exclude_projects=("secret-a", "secret-b"),
            timeout=5.0,
        )

    mock_cls.assert_called_once_with(trust_env=False)
    fake_client.get.assert_called_once_with(
        "http://127.0.0.1:37801/deep",
        params={"q": "direct search", "limit": 5, "exclude_projects": "secret-a,secret-b"},
        timeout=2.0,
    )
    assert hits == [
        {
            "score": 0.91,
            "relevance_score": 0.91,
            "source": "akari_mem",
            "memory": {
                "id": "akari:42",
                "partition_id": "akari_mem",
                "content": "Architecture Note\nUse direct /deep search",
                "tags": ["arch", "federated"],
                "project": "career",
            },
        }
    ]
    assert not list(tmp_path.rglob("*.npz"))


def test_search_knowledge_sidecar_http_omits_empty_exclude_param() -> None:
    settings = Settings(akari_mem_url="http://127.0.0.1:37801")
    fake_response = MagicMock()
    fake_response.status_code = 200
    fake_response.json.return_value = []
    fake_client = MagicMock()
    fake_client.__enter__.return_value = fake_client
    fake_client.__exit__.return_value = False
    fake_client.get.return_value = fake_response

    with patch("hebb.retrieval.federated.httpx.Client", return_value=fake_client):
        hits = search_knowledge_sidecar("hello", settings=settings, limit=3, exclude_projects=(), timeout=1.2)

    assert hits == []
    fake_client.get.assert_called_once_with(
        "http://127.0.0.1:37801/deep",
        params={"q": "hello", "limit": 3},
        timeout=1.2,
    )


@pytest.mark.parametrize(
    "failure_mode",
    ["http_500", "timeout", "bad_json", "non_list_json"],
)
def test_search_knowledge_sidecar_falls_back_to_readonly_sqlite(tmp_path: Path, failure_mode: str) -> None:
    db_path = tmp_path / "akari-mem.db"
    _create_tokenized_kb_db(
        db_path,
        [
            (7, "SQLite FTS5 Fallback", "Direct read only search works", "sqlite,fts", "legal"),
            (8, "Excluded Entry", "Direct read only search excluded", "sqlite,fts", "SecretRepo"),
            (9, "Similar Name Kept", "Direct read only search partial name", "sqlite,fts", "SecretRepo-notes"),
        ],
    )
    settings = Settings(akari_mem_url="http://127.0.0.1:37801", akari_mem_db_path=str(db_path))

    fake_client = MagicMock()
    fake_client.__enter__.return_value = fake_client
    fake_client.__exit__.return_value = False

    if failure_mode == "http_500":
        resp = MagicMock(status_code=500)
        fake_client.get.return_value = resp
    elif failure_mode == "timeout":
        fake_client.get.side_effect = httpx.ReadTimeout("timed out")
    elif failure_mode == "bad_json":
        resp = MagicMock(status_code=200)
        resp.json.side_effect = ValueError("invalid json")
        fake_client.get.return_value = resp
    else:
        resp = MagicMock(status_code=200)
        resp.json.return_value = {"error": "unexpected dict"}
        fake_client.get.return_value = resp

    with patch("hebb.retrieval.federated.httpx.Client", return_value=fake_client):
        hits = search_knowledge_sidecar(
            "Direct read only search",
            settings=settings,
            limit=5,
            exclude_projects=("secretrepo",),
            timeout=1.0,
        )

    ids = [h["memory"]["id"] for h in hits]
    assert "akari:7" in ids
    assert "akari:9" in ids
    assert "akari:8" not in ids
    assert all(h["source"] == "akari_mem" for h in hits)
    assert not list(tmp_path.rglob("*.npz"))


def test_search_knowledge_sidecar_missing_db_and_env_loader_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Missing explicit db_path returns [] cleanly without creating the DB
    missing_db = tmp_path / "does-not-exist.db"
    settings_missing = Settings(akari_mem_url="http://127.0.0.1:59999", akari_mem_db_path=str(missing_db))
    assert search_knowledge_sidecar("anything", settings=settings_missing, timeout=0.1) == []
    assert not missing_db.exists()

    # When akari_mem_db_path is None, resolves via akari_mem.env_loader.resolve_config()["data_dir"]
    data_dir = tmp_path / "kb-data"
    data_dir.mkdir()
    default_db = data_dir / "akari-mem.db"
    _create_tokenized_kb_db(default_db, [(1, "Default Data Dir", "Found via resolve_config", "cfg", "")])
    monkeypatch.setenv("AKARI_MEM_DATA_DIR", str(data_dir))

    settings_default = Settings(akari_mem_url="http://127.0.0.1:59999", akari_mem_db_path=None)
    hits = search_knowledge_sidecar("resolve_config", settings=settings_default, timeout=0.1)
    assert len(hits) == 1
    assert hits[0]["memory"]["id"] == "akari:1"
    assert not list(tmp_path.rglob("*.npz"))


def test_federated_recall_concurrent_partial_failure_and_nonblocking_timeout(tmp_path: Path) -> None:
    settings = Settings(
        akari_mem_url="http://127.0.0.1:59999",
        akari_mem_db_path=str(tmp_path / "none.db"),
        federated_timeout_seconds=0.15,
    )
    sample_hebb = [{"score": 0.9, "memory": {"content": "hebb hit"}}]
    sample_kb = [{"score": 0.85, "source": "akari_mem", "memory": {"content": "kb hit"}}]

    # 1. Both succeed
    with patch("hebb.retrieval.federated.search_knowledge_sidecar", return_value=sample_kb):
        h_hits, k_hits = federated_recall("q", hebb_fetcher=lambda: sample_hebb, settings=settings)
    assert h_hits == sample_hebb
    assert k_hits == sample_kb

    # 2. hebb raises -> kb still returns intact
    def _boom() -> list[dict[str, Any]]:
        raise RuntimeError("hebb down")

    with patch("hebb.retrieval.federated.search_knowledge_sidecar", return_value=sample_kb):
        h_hits, k_hits = federated_recall("q", hebb_fetcher=_boom, settings=settings)
    assert h_hits == []
    assert k_hits == sample_kb

    # 3. kb raises -> hebb still returns intact
    with patch("hebb.retrieval.federated.search_knowledge_sidecar", side_effect=RuntimeError("kb boom")):
        h_hits, k_hits = federated_recall("q", hebb_fetcher=lambda: sample_hebb, settings=settings)
    assert h_hits == sample_hebb
    assert k_hits == []

    # 4. kb hangs past timeout -> returns promptly with hebb intact (does not block on hung worker)
    release_kb = threading.Event()

    def _hung_kb(*_args: Any, **_kwargs: Any) -> list[dict[str, Any]]:
        release_kb.wait(timeout=2.0)
        return sample_kb

    try:
        t0 = time.monotonic()
        with patch("hebb.retrieval.federated.search_knowledge_sidecar", side_effect=_hung_kb):
            h_hits, k_hits = federated_recall("q", hebb_fetcher=lambda: sample_hebb, settings=settings, timeout=0.1)
        elapsed = time.monotonic() - t0
        assert elapsed < 0.6
        assert h_hits == sample_hebb
        assert k_hits == []
    finally:
        release_kb.set()

    # 5. hebb hangs past timeout -> returns promptly with kb intact
    release_hebb = threading.Event()

    def _hung_hebb() -> list[dict[str, Any]]:
        release_hebb.wait(timeout=2.0)
        return sample_hebb

    try:
        t0 = time.monotonic()
        with patch("hebb.retrieval.federated.search_knowledge_sidecar", return_value=sample_kb):
            h_hits, k_hits = federated_recall("q", hebb_fetcher=_hung_hebb, settings=settings, timeout=0.1)
        elapsed = time.monotonic() - t0
        assert elapsed < 0.6
        assert h_hits == []
        assert k_hits == sample_kb
    finally:
        release_hebb.set()

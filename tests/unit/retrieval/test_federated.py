"""Unit tests for unified direct-sidecar federated retrieval."""

from __future__ import annotations

import math
import sqlite3
import subprocess
import sys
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
    _fts_terms,
    _readonly_sqlite_uri,
    excluded_knowledge_projects,
    federated_recall,
    merge_federated_candidates,
    normalize_akari_record,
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
    assert settings.federated_timeout_seconds == 8.0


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
            timeout=12.0,
        )

    mock_cls.assert_called_once_with(trust_env=False)
    fake_client.get.assert_called_once_with(
        "http://127.0.0.1:37801/deep",
        params={"q": "direct search", "limit": 5, "exclude_projects": "secret-a,secret-b"},
        timeout=8.0,
    )
    # LocalReranker / APIReranker emit post-sigmoid [0, 1] probabilities — must NOT be double-sigmoided.
    assert hits == [
        {
            "score": pytest.approx(0.91),
            "relevance_score": pytest.approx(0.91),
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
    # SQLite FTS5 fallback must score strictly below strict recall floors (0.40 / 0.55)
    # so degraded keyword matches never bypass relevance gates as false positives.
    assert [h["score"] for h in hits] == [pytest.approx(0.35), pytest.approx(0.34)]
    assert all(h["score"] < 0.40 for h in hits)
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


def test_sqlite_readonly_uri_special_chars_and_immutability(tmp_path: Path) -> None:
    special_dir = tmp_path / "dir #1?q=50% with spaces"
    special_dir.mkdir(parents=True)
    db_path = special_dir / "akari-mem.db"
    _create_tokenized_kb_db(
        db_path,
        [(10, "Special URI Note", "Safe readonly lookup across special path characters", "uri,ro", "personal")],
    )

    uri = _readonly_sqlite_uri(db_path)
    assert "%23" in uri
    assert "%3F" in uri
    assert "%25" in uri
    assert "%20" in uri
    assert uri.endswith("?mode=ro")

    # Opening the exact read-only URI must reject mutations.
    conn = sqlite3.connect(uri, uri=True)
    try:
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            conn.execute("INSERT INTO memories (id, title, text) VALUES (99, 'bad', 'write')")
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            conn.execute("DELETE FROM memories WHERE id = 10")
    finally:
        conn.close()

    before_bytes = db_path.read_bytes()
    settings = Settings(akari_mem_url="http://127.0.0.1:59999", akari_mem_db_path=str(db_path))
    hits = search_knowledge_sidecar("readonly lookup", settings=settings, limit=5, timeout=0.0)
    assert [h["memory"]["id"] for h in hits] == ["akari:10"]
    assert db_path.read_bytes() == before_bytes
    assert not list(special_dir.glob("*.db-*"))
    assert not list(tmp_path.rglob("*.npz"))


def test_sqlite_fts5_escaping_and_and_to_or_fallback(tmp_path: Path) -> None:
    db_path = tmp_path / "akari-mem.db"
    _create_tokenized_kb_db(
        db_path,
        [
            (1, "Alpha Beta Doc", "Contains alpha and beta together", "t1", ""),
            (2, "Alpha Only Doc", "Contains alpha without the second word", "t2", ""),
            (3, "Hebb Rerank Guide", "Cross encoder rerank calibration notes", "hebb", "career"),
        ],
    )
    settings = Settings(akari_mem_url="http://127.0.0.1:59999", akari_mem_db_path=str(db_path))

    # Quotes (balanced and unterminated) must not raise FTS5 syntax errors.
    quote_hits = search_knowledge_sidecar('hebb "rerank" "unterminated', settings=settings, limit=5, timeout=0.0)
    assert any(h["memory"]["id"] == "akari:3" for h in quote_hits)

    # Boolean and NEAR operators are escaped as literal tokens and fall back safely to OR.
    op_hits = search_knowledge_sidecar("NOT AND OR NEAR/2 hebb", settings=settings, limit=5, timeout=0.0)
    assert any(h["memory"]["id"] == "akari:3" for h in op_hits)

    # Column-filter syntax (col:term) must not raise "no such column" errors.
    col_hits = search_knowledge_sidecar("bogus_col:missing hebb", settings=settings, limit=5, timeout=0.0)
    assert any(h["memory"]["id"] == "akari:3" for h in col_hits)
    assert search_knowledge_sidecar("bogus_col:only", settings=settings, limit=5, timeout=0.0) == []

    # Punctuation-only queries yield zero FTS terms and empty results cleanly.
    assert _fts_terms('!!! ??? --- """ ()* :') == []
    assert search_knowledge_sidecar('!!! ??? --- """ ()* :', settings=settings, limit=5, timeout=0.0) == []

    # AND succeeds when a row matches all terms (does not widen to OR).
    and_hits = search_knowledge_sidecar("alpha beta", settings=settings, limit=5, timeout=0.0)
    assert [h["memory"]["id"] for h in and_hits] == ["akari:1"]

    # AND fails (0 rows) -> falls back to OR and retrieves rows matching surviving terms.
    or_hits = search_knowledge_sidecar("alpha nonexistent_xyz_term", settings=settings, limit=5, timeout=0.0)
    assert {h["memory"]["id"] for h in or_hits} == {"akari:1", "akari:2"}


def test_known_denied_engineering_repos_from_engineering_sqlite(tmp_path: Path) -> None:
    workspace = tmp_path / "ws #1?% space"
    workspace.mkdir(parents=True)
    denied_parent = tmp_path / "denied-root"
    deep_denied = denied_parent / "org" / "team" / "deep-denied-repo"
    (deep_denied / ".git").mkdir(parents=True)

    # Linked worktree stored outside denied_parent whose gitdir lives inside denied_parent.
    external_wt = tmp_path / "ext-wt-from-db"
    external_wt.mkdir()
    wt_gitdir = deep_denied / ".git" / "worktrees" / "ext-wt-from-db"
    wt_gitdir.mkdir(parents=True)
    (external_wt / ".git").write_text(f"gitdir: {wt_gitdir}\n", encoding="utf-8")

    allowed_repo = tmp_path / "allowed-repo"
    (allowed_repo / ".git").mkdir(parents=True)

    eng_db = workspace / "engineering.sqlite3"
    conn = sqlite3.connect(eng_db)
    try:
        conn.execute("CREATE TABLE repositories (id INTEGER PRIMARY KEY, root TEXT)")
        conn.executemany(
            "INSERT INTO repositories (root) VALUES (?)",
            [
                (str(deep_denied),),
                (str(external_wt),),
                (str(allowed_repo),),
                ("",),
                (None,),
            ],
        )
        conn.commit()
    finally:
        conn.close()

    settings = Settings(home_dir=workspace, engineering_denylist=[str(denied_parent)])
    excluded = excluded_knowledge_projects(settings)
    assert "deep-denied-repo" in excluded
    assert project_key(deep_denied) in excluded
    assert "ext-wt-from-db" in excluded
    assert project_key(external_wt) in excluded
    assert "allowed-repo" not in excluded
    assert project_key(allowed_repo) not in excluded

    # engineering.sqlite3 without a repositories table must degrade cleanly.
    empty_ws = tmp_path / "empty-eng-ws"
    empty_ws.mkdir()
    conn2 = sqlite3.connect(empty_ws / "engineering.sqlite3")
    try:
        conn2.execute("CREATE TABLE unrelated (x INTEGER)")
        conn2.commit()
    finally:
        conn2.close()
    empty_settings = Settings(home_dir=empty_ws, engineering_denylist=[str(denied_parent)])
    assert "deep-denied-repo" not in excluded_knowledge_projects(empty_settings)


def test_normalize_akari_record_score_normalization_and_edge_cases() -> None:
    # Negative cross-encoder logits map to positive (0, 0.5) via sigmoid (never negative).
    neg = normalize_akari_record({"id": 1, "title": "T", "text": "B", "rerank_score": -0.3})
    assert neg["score"] == pytest.approx(1.0 / (1.0 + math.exp(0.3)))
    assert 0.0 < neg["score"] < 0.5
    assert neg["relevance_score"] == neg["score"]

    # Large positive and extreme logits stay bounded in [0.0, 1.0] without OverflowError.
    large_pos = normalize_akari_record({"id": 2, "title": "T", "text": "B", "rerank_score": 6.0})
    assert large_pos["score"] == pytest.approx(1.0 / (1.0 + math.exp(-6.0)))
    assert 0.99 < large_pos["score"] < 1.0

    extreme_pos = normalize_akari_record({"id": 3, "title": "T", "text": "B", "rerank_score": 1000.0})
    extreme_neg = normalize_akari_record({"id": 4, "title": "T", "text": "B", "rerank_score": -1000.0})
    assert extreme_pos["score"] == 1.0
    assert extreme_neg["score"] == 0.0

    # Post-sigmoid [0, 1] probabilities from LocalReranker are preserved verbatim (no double-sigmoid).
    prob_hi = normalize_akari_record({"id": 20, "title": "T", "text": "B", "rerank_score": 0.8994})
    prob_lo = normalize_akari_record({"id": 21, "title": "T", "text": "B", "rerank_score": 1.6e-5})
    assert prob_hi["score"] == pytest.approx(0.8994)
    assert prob_lo["score"] == pytest.approx(1.6e-5)
    assert prob_lo["score"] < 0.01  # Never inflated to ~0.5000 by a second sigmoid!

    # Strict monotonicity across 0 and 1 boundaries for legacy raw-logit batches (is_logit=True).
    logits = [-5.0, -0.3, 0.0, 0.5, 0.9, 1.0, 1.2, 6.0]
    mapped = [
        normalize_akari_record({"id": i, "text": "x", "rerank_score": x}, is_logit=True)["score"]
        for i, x in enumerate(logits)
    ]
    assert all(0.0 <= s <= 1.0 for s in mapped)
    assert mapped == sorted(mapped)
    assert len(set(mapped)) == len(mapped)

    # rrf_score (k=60 2-list max = 2/61) scales onto [0.0, 1.0] comparable to SQLite fallback (0.65).
    rrf_single = normalize_akari_record({"id": 5, "text": "x", "rrf_score": 1.0 / 61.0})
    rrf_mid = normalize_akari_record({"id": 6, "text": "x", "rrf_score": 0.025})
    rrf_dual = normalize_akari_record({"id": 7, "text": "x", "rrf_score": 2.0 / 61.0})
    rrf_neg = normalize_akari_record({"id": 8, "text": "x", "rrf_score": -0.01})
    rrf_over = normalize_akari_record({"id": 9, "text": "x", "rrf_score": 0.5})
    assert rrf_single["score"] == pytest.approx(0.5)
    assert rrf_mid["score"] > 0.65
    assert rrf_dual["score"] == pytest.approx(1.0)
    assert rrf_neg["score"] == 0.0
    assert rrf_over["score"] == 1.0
    assert rrf_single["score"] < rrf_mid["score"] < rrf_dual["score"]

    # score and vec_score clamp into [0.0, 1.0].
    assert normalize_akari_record({"id": 10, "text": "x", "score": 0.75})["score"] == 0.75
    assert normalize_akari_record({"id": 11, "text": "x", "score": 2.5})["score"] == 1.0
    assert normalize_akari_record({"id": 12, "text": "x", "score": -0.4})["score"] == 0.0
    assert normalize_akari_record({"id": 13, "text": "x", "vec_score": -0.2})["score"] == 0.0
    assert normalize_akari_record({"id": 14, "text": "x", "vec_score": 0.82})["score"] == 0.82

    # Invalid score types (bool, NaN, Inf, string) are skipped to next valid key or default_score.
    for bad in (True, False, float("nan"), float("inf"), float("-inf"), "-", None):
        fallback_to_rrf = normalize_akari_record({"id": 15, "text": "x", "rerank_score": bad, "rrf_score": 1.0 / 61.0})
        assert fallback_to_rrf["score"] == pytest.approx(0.5)
        fallback_to_default = normalize_akari_record({"id": 16, "text": "x", "rerank_score": bad}, default_score=0.58)
        assert fallback_to_default["score"] == 0.58

    # Missing score uses clamped default_score; non-finite default_score falls back to 0.35.
    assert normalize_akari_record({"id": 17, "text": "x"})["score"] == 0.35
    assert normalize_akari_record({"id": 18, "text": "x"}, default_score=1.5)["score"] == 1.0
    assert normalize_akari_record({"id": 19, "text": "x"}, default_score=float("nan"))["score"] == 0.35


def test_search_knowledge_sidecar_http_client_side_exclude_post_filtering(tmp_path: Path) -> None:
    settings = Settings(
        akari_mem_url="http://127.0.0.1:37801",
        akari_mem_db_path=str(tmp_path / "missing.db"),
    )
    fake_response = MagicMock()
    fake_response.status_code = 200
    # Simulate an upstream /deep endpoint that failed to filter excluded projects server-side.
    fake_response.json.return_value = [
        {"id": 1, "title": "Leaked 1", "text": "secret body", "project": " Secret-A ", "rerank_score": 4.0},
        {"id": 2, "title": "Personal", "text": "keep personal", "project": "", "rerank_score": 1.5},
        {"id": 3, "title": "Leaked 2", "text": "denied body", "project": "DENIED-REPO", "rerank_score": 3.0},
        {"id": 4, "title": "Career", "text": "keep career", "project": "career", "rerank_score": 0.5},
        {"id": 5, "title": "Legal", "text": "beyond limit", "project": "legal", "rerank_score": 0.2},
    ]
    fake_client = MagicMock()
    fake_client.__enter__.return_value = fake_client
    fake_client.__exit__.return_value = False
    fake_client.get.return_value = fake_response

    with patch("hebb.retrieval.federated.httpx.Client", return_value=fake_client):
        hits = search_knowledge_sidecar(
            "notes",
            settings=settings,
            limit=2,
            exclude_projects=("secret-a", "denied-repo"),
            timeout=1.0,
        )

    assert [h["memory"]["id"] for h in hits] == ["akari:2", "akari:4"]
    assert all(0.0 <= h["score"] <= 1.0 for h in hits)


def test_merge_federated_candidates_boundary_cases() -> None:
    hebb = [
        {"score": 0.95, "source": "hebb", "memory": {"content": "h1"}},
        {"score": 0.85, "source": "hebb", "memory": {"content": "h2"}},
        {"score": 0.75, "source": "hebb", "memory": {"content": "h3"}},
    ]
    kb = [
        {"score": 0.90, "source": "akari_mem", "memory": {"content": "k1"}},
        {"score": 0.60, "source": "akari_mem", "memory": {"content": "k2"}},
        {"score": 0.50, "source": "akari_mem", "memory": {"content": "k3"}},
    ]

    # 1. per_source_quota=0 -> pure score-descending merge across both pools.
    no_quota = merge_federated_candidates(hebb, kb, max_total=3, per_source_quota=0)
    assert [m["memory"]["content"] for m in no_quota] == ["h1", "k1", "h2"]

    # 2. max_total < 2 * per_source_quota -> round 1 picks one from each, round 2 picks higher-scored item.
    odd_total = merge_federated_candidates(hebb, kb, max_total=3, per_source_quota=2)
    assert [m["memory"]["content"] for m in odd_total] == ["h1", "k1", "h2"]
    top_one = merge_federated_candidates(hebb, kb, max_total=1, per_source_quota=2)
    assert [m["memory"]["content"] for m in top_one] == ["h1"]

    # 3. Cross-source tie-breaking -> equal scores favor Hebb; strictly higher KB score wins.
    tie_hebb = [{"score": 0.80, "source": "hebb", "memory": {"content": "shared fact"}}]
    tie_kb = [{"score": 0.80, "source": "akari_mem", "memory": {"content": "shared   fact"}}]
    tied = merge_federated_candidates(tie_hebb, tie_kb, max_total=4, per_source_quota=2)
    assert len(tied) == 1
    assert tied[0]["source"] == "hebb"

    kb_wins_tie = merge_federated_candidates(
        tie_hebb,
        [{"score": 0.81, "source": "akari_mem", "memory": {"content": "shared fact"}}],
        max_total=4,
        per_source_quota=2,
    )
    assert len(kb_wins_tie) == 1
    assert kb_wins_tie[0]["source"] == "akari_mem"

    # 4. Empty single pool backfill -> surviving pool fills up to max_total.
    only_kb = merge_federated_candidates([], kb, max_total=3, per_source_quota=2)
    assert [m["memory"]["content"] for m in only_kb] == ["k1", "k2", "k3"]
    only_hebb = merge_federated_candidates(hebb, [], max_total=3, per_source_quota=2)
    assert [m["memory"]["content"] for m in only_hebb] == ["h1", "h2", "h3"]
    assert merge_federated_candidates([], [], max_total=4, per_source_quota=2) == []

    # 5. Within-pool dedup keeps the highest-scored copy before quota allocation.
    dup_within_hebb = [
        {"score": 0.50, "memory": {"content": "duplicate entry"}},
        {"score": 0.92, "memory": {"content": "Duplicate   Entry"}},
        {"score": 0.70, "memory": {"content": "second hebb"}},
    ]
    dup_within_kb = [
        {"score": 0.40, "memory": {"content": "kb dup"}},
        {"score": 0.88, "memory": {"content": "KB   DUP"}},
    ]
    deduped = merge_federated_candidates(dup_within_hebb, dup_within_kb, max_total=4, per_source_quota=2)
    assert len(deduped) == 3
    assert [m["score"] for m in deduped] == [0.92, 0.88, 0.70]


def test_merge_federated_candidates_guards_malformed_items() -> None:
    malformed_hebb: list[Any] = [
        {"score": 0.9, "memory": "oops"},
        "not-a-dict",
        123,
        {"score": "nan-text", "memory": None},
        {"score": 0.82, "memory": {"content": "valid hebb hit"}},
    ]
    malformed_kb: list[Any] = [
        {"score": 0.88, "memory": 42},
        {"score": 0.75, "memory": {"content": "valid kb hit"}},
    ]
    merged = merge_federated_candidates(malformed_hebb, malformed_kb, max_total=4, per_source_quota=2)
    contents = [m["memory"]["content"] for m in merged if isinstance(m.get("memory"), dict) and m["memory"].get("content")]
    assert "valid hebb hit" in contents
    assert "valid kb hit" in contents


def test_federated_recall_hung_worker_does_not_delay_subprocess_exit(tmp_path: Path) -> None:
    """Daemon worker threads must not block Python interpreter shutdown (unlike ThreadPoolExecutor)."""
    script = (
        "import time\n"
        "from unittest.mock import patch\n"
        "from hebb.config.settings import Settings\n"
        "from hebb.retrieval.federated import federated_recall\n"
        "def slow_hebb():\n"
        "    time.sleep(3.5)\n"
        "    return [{'score': 0.9, 'memory': {'content': 'late'}}]\n"
        "kb = [{'score': 0.85, 'source': 'akari_mem', 'memory': {'content': 'fast kb'}}]\n"
        "settings = Settings(akari_mem_url='http://127.0.0.1:59999')\n"
        "with patch('hebb.retrieval.federated.search_knowledge_sidecar', return_value=kb):\n"
        "    h, k = federated_recall('q', hebb_fetcher=slow_hebb, settings=settings, timeout=0.1)\n"
        "assert h == [] and len(k) == 1\n"
    )
    t0 = time.monotonic()
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=5.0,
        check=False,
    )
    elapsed = time.monotonic() - t0
    assert proc.returncode == 0, proc.stderr
    assert elapsed < 2.0, f"Subprocess hung at exit for {elapsed:.2f}s (expected < 2.0s)"

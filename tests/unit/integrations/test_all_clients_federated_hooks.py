"""Unified federated recall hook tests across Claude Code, Codex, and Antigravity."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import httpx
import pytest

from akari_mem.tokenizer import tokenize_for_fts
from hebb.config.tracking import project_key
from hebb.integrations.antigravity import hooks as agy_hooks
from hebb.integrations.antigravity import observer as agy_observer
from hebb.integrations.antigravity.observer import JudgeDecision, RewriteDecision
from hebb.integrations.claude_code import _client as cc_client
from hebb.integrations.claude_code import recall as cc_recall
from hebb.integrations.codex import recall as codex_recall
from hebb.retrieval.federated import normalize_akari_record


def _create_sidecar_db(db_path: Path, rows: list[tuple[int, str, str, str, str]]) -> None:
    """Create a read-ready akari-mem SQLite DB with tokenized FTS5 entries."""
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


class _FakeHebbResponse:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict[str, Any]:
        return self._payload


class _FakeHebbClient:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._payload = payload
        self.calls: list[tuple[str, dict[str, Any] | None]] = []
        self.closed = False

    def post(self, path: str, json: dict[str, Any] | None = None) -> _FakeHebbResponse:
        self.calls.append((path, json))
        return _FakeHebbResponse(self._payload)

    def close(self) -> None:
        self.closed = True


def test_observer_preserves_akari_domain_entities_and_judge_checks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Observer keeps Akari domain entity rules and Judge ``checks`` enforcement intact."""
    rules_map = dict(agy_observer._DOMAIN_RULES)
    assert "乐宜收" in rules_map["legal_leyishou"]
    assert "冯泓楷" in rules_map["legal_leyishou"]
    assert "蚂蚁数科" in rules_map["work_ant"]
    assert "中金财富" in rules_map["work_ant"]

    legal_mem = {"title": "乐宜收仲裁进度", "tags": ["仲裁"], "project": "乐宜收"}
    work_mem = {"title": "蚂蚁数科周报", "tags": ["周报"], "project": "蚂蚁数科"}
    assert agy_observer.infer_memory_domain(legal_mem)[0] == "legal_leyishou"
    assert agy_observer.infer_memory_domain(work_mem)[0] == "work_ant"
    assert agy_observer.is_domain_compatible("tech_eng", legal_mem) is False
    assert agy_observer.is_domain_compatible("legal_leyishou", legal_mem) is True

    assert '"checks"' in agy_observer._JUDGE_SYSTEM_PROMPT
    assert '"same_topic"' in agy_observer._JUDGE_SYSTEM_PROMPT
    assert '"helpful"' in agy_observer._JUDGE_SYSTEM_PROMPT

    candidates = [
        {"score": 0.9, "memory": {"partition_id": "mem_semantic", "content": "Unrelated topic hit", "tags": []}},
        {"score": 0.85, "memory": {"partition_id": "mem_semantic", "content": "Relevant helpful hit", "tags": []}},
    ]
    monkeypatch.setattr(
        agy_observer,
        "_call_observer_llm",
        lambda *_args, **_kwargs: (
            {
                "topic": "Hebb检索",
                "checks": [
                    {"i": 1, "same_topic": False, "helpful": True},
                    {"i": 2, "same_topic": True, "helpful": True},
                ],
                "keep": [1, 2],
                "reason": "第2条直接相关",
            },
            "ok",
            8.0,
        ),
    )
    decision = agy_observer.judge_memories("", "Hebb 检索怎么优化", candidates)
    assert decision.status == "ok"
    assert decision.kept_indices == [1]


def test_claude_code_cjk_single_char_recall_preserved(capsys: pytest.CaptureFixture[str]) -> None:
    """Single-char CJK recall and 2500-char progressive truncation remain preserved."""
    assert cc_recall._is_recall_worthy("茶") is True
    assert cc_recall._is_recall_worthy("hi") is False
    assert cc_recall._is_recall_worthy("rust") is True
    assert cc_recall._MAX_INJECT_CHARS == 2500

    long_text = "x" * 2800
    cc_recall._emit([{"score": 0.88, "memory": {"partition_id": "akari_mem", "content": long_text, "tags": ["kb"]}}])
    out = capsys.readouterr().out
    assert '<cross-session-memory source="hebb" count="1">' in out
    assert ("x" * 2500 + "...") in out
    assert ("x" * 2501) not in out


def test_antigravity_session_start_invokes_federated_recall(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """Antigravity SessionStart routes through federated_recall and merges Hebb + sidecar hits."""
    monkeypatch.setenv("HEBB_HOME", str(tmp_path))
    monkeypatch.setattr(
        agy_hooks,
        "read_hook_input",
        lambda: {"conversationId": "conv-ss-1", "cwd": str(tmp_path)},
    )
    monkeypatch.setattr(agy_hooks, "write_audit_event", lambda *_args, **_kwargs: None)

    captured: list[dict[str, Any]] = []

    def _fake_federated_recall(
        query: str,
        *,
        hebb_fetcher: Any,
        settings: Any,
        cwd: Any = None,
        limit: int = 5,
        timeout: float | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        captured.append({"query": query, "cwd": cwd, "limit": limit, "settings": settings})
        hebb_hit = {
            "score": 0.84,
            "relevance_score": 0.84,
            "memory": {
                "id": "mem-pref-1",
                "partition_id": "mem_preference",
                "content": "Prefer concise bullet summaries",
                "tags": ["pref"],
            },
        }
        kb_hit = normalize_akari_record(
            {
                "id": 9,
                "title": "开发规范",
                "text": "提交前运行 ruff 与 mypy",
                "tags": "workflow,quality",
                "project": "personal",
                "score": 0.78,
            }
        )
        return [hebb_hit], [kb_hit]

    monkeypatch.setattr(agy_hooks, "federated_recall", _fake_federated_recall)

    agy_hooks.handle_session_start()

    assert len(captured) == 1
    assert "用户偏好" in captured[0]["query"]
    assert captured[0]["cwd"] == str(tmp_path)

    payload = json.loads(capsys.readouterr().out)
    sys_msg = payload["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert '<cross-session-memory source="hebb" count="2">' in sys_msg
    assert "Prefer concise bullet summaries" in sys_msg
    assert "[akari_mem id=akari:9]" in sys_msg
    assert "提交前运行 ruff 与 mypy" in sys_msg


def test_pre_invocation_keeps_llm_rewritten_query_with_context(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """Multi-turn coreference keeps exact LLM-rewritten query without regex overwrite."""
    monkeypatch.setenv("HEBB_HOME", str(tmp_path))
    monkeypatch.setattr(agy_hooks, "_STATE_FILE", tmp_path / "recall-state.json")
    monkeypatch.setattr(agy_hooks, "_log_pre", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        agy_hooks,
        "read_hook_input",
        lambda: {
            "conversationId": "conv-ctx-1",
            "lastUserInput": "那这个方案后来怎么改的？",
            "transcriptPath": str(tmp_path / "transcript.jsonl"),
            "cwd": str(tmp_path),
        },
    )
    monkeypatch.setattr(
        agy_hooks,
        "extract_recent_context",
        lambda *_args, **_kwargs: "User: 昨天讨论过 Hebb 检索重构\nAssistant: 我们对比了 RRF 和交叉编码器。",
    )

    rewritten_query = "Hebb 检索重构 RRF 与交叉编码器最终方案"
    monkeypatch.setattr(
        agy_hooks,
        "rewrite_query",
        lambda context, prompt, timeout=4.0: RewriteDecision(
            need_memory=True,
            domain="tech_eng",
            query=rewritten_query,
            status="ok",
            elapsed_ms=11.0,
        ),
    )

    seen_queries: list[str] = []
    kb_hit = normalize_akari_record(
        {
            "id": 15,
            "title": "Hebb 检索重构结论",
            "text": "采用三路 RRF 加本地交叉编码器重排",
            "tags": "hebb,rerank",
            "project": "claude-code-tools",
            "score": 0.91,
        }
    )

    def _fake_federated_recall(
        query: str,
        *,
        hebb_fetcher: Any,
        settings: Any,
        cwd: Any = None,
        limit: int = 5,
        timeout: float | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        seen_queries.append(query)
        return [], [kb_hit]

    monkeypatch.setattr(agy_hooks, "federated_recall", _fake_federated_recall)
    monkeypatch.setattr(
        agy_hooks,
        "judge_memories",
        lambda context, prompt, pool, max_keep=2, timeout=4.0: JudgeDecision(
            kept_indices=[0],
            topic="Hebb检索重构",
            reason="直接回答最终方案",
            status="ok",
            elapsed_ms=9.0,
        ),
    )

    agy_hooks.handle_pre_invocation()

    assert seen_queries == [rewritten_query]
    payload = json.loads(capsys.readouterr().out)
    sys_msg = payload["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert "[akari_mem id=akari:15]" in sys_msg
    assert "采用三路 RRF 加本地交叉编码器重排" in sys_msg


def test_claude_code_handle_and_prompt_federated_merge(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """Claude Code SessionStart and UserPromptSubmit both merge Hebb and akari_mem hits."""
    monkeypatch.setenv("HEBB_HOME", str(tmp_path))
    monkeypatch.setattr(cc_recall, "write_audit_event", lambda *_args, **_kwargs: None)

    hebb_payload = {
        "results": [
            {
                "score": 0.90,
                "memory": {
                    "id": "h-dup",
                    "partition_id": "mem_semantic",
                    "content": "Shared architecture decision across stores",
                    "tags": ["arch"],
                    "metadata": {"session_id": "old-session"},
                },
            },
            {
                "score": 0.82,
                "memory": {
                    "id": "h-uniq",
                    "partition_id": "mem_preference",
                    "content": "Hebb unique memory item",
                    "tags": ["pref"],
                    "metadata": {"session_id": "old-session"},
                },
            },
        ]
    }
    kb_hits = [
        normalize_akari_record(
            {
                "id": 1,
                "title": "",
                "text": "Shared architecture decision across stores",
                "tags": "arch",
                "project": "personal",
                "score": 0.70,
            }
        ),
        normalize_akari_record(
            {
                "id": 2,
                "title": "Sidecar Note",
                "text": "Knowledge base unique fact",
                "tags": "kb",
                "project": "personal",
                "score": 0.85,
            }
        ),
    ]

    monkeypatch.setattr("hebb.retrieval.federated.search_knowledge_sidecar", lambda *_a, **_kw: list(kb_hits))

    # 1. SessionStart (handle)
    client_ss = _FakeHebbClient(hebb_payload)
    monkeypatch.setattr(cc_recall, "read_hook_input", lambda: {"session_id": "s-cur", "cwd": str(tmp_path)})
    monkeypatch.setattr(cc_recall, "get_client", lambda timeout=20: client_ss)
    cc_recall.handle()

    out_ss = capsys.readouterr().out
    assert '<cross-session-memory source="hebb" count="3">' in out_ss
    assert out_ss.count("Shared architecture decision across stores") == 1
    assert "Hebb unique memory item" in out_ss
    assert "[akari_mem]" in out_ss
    assert "Knowledge base unique fact" in out_ss
    assert client_ss.closed is True

    # 2. UserPromptSubmit (handle_prompt)
    client_prompt = _FakeHebbClient(hebb_payload)
    monkeypatch.setattr(
        cc_recall,
        "read_hook_input",
        lambda: {"session_id": "s-cur", "prompt": "architecture decision", "cwd": str(tmp_path)},
    )
    monkeypatch.setattr(cc_recall, "get_client", lambda timeout=5: client_prompt)
    cc_recall.handle_prompt()

    out_prompt = capsys.readouterr().out
    assert '<cross-session-memory source="hebb" count="3">' in out_prompt
    assert out_prompt.count("Shared architecture decision across stores") == 1
    assert "Knowledge base unique fact" in out_prompt
    assert client_prompt.closed is True


def test_claude_code_hebb_offline_sidecar_resilience(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """When Hebb daemon is unreachable, Claude Code hooks still return akari_mem SQLite hits."""
    db_path = tmp_path / "akari-mem.db"
    _create_sidecar_db(
        db_path,
        [
            (101, "Offline Resilience Note", "Recent context and user preferences fallback", "pref", ""),
            (102, "茶 偏好", "用户喜欢每天下午泡一杯茶，偏爱西湖龙井", "tea", "personal"),
        ],
    )
    monkeypatch.setenv("HEBB_HOME", str(tmp_path))
    monkeypatch.setenv("HEBB_AKARI_MEM_ENABLED", "1")
    monkeypatch.setenv("AKARI_MEM_URL", "http://127.0.0.1:59999")
    monkeypatch.setenv("AKARI_MEM_DB_PATH", str(db_path))
    monkeypatch.setattr(cc_recall, "write_audit_event", lambda *_args, **_kwargs: None)

    def _boom(timeout: float = 5) -> Any:
        raise ConnectionError("hebb daemon offline")

    monkeypatch.setattr(cc_recall, "get_client", _boom)

    # SessionStart survives Hebb failure
    monkeypatch.setattr(cc_recall, "read_hook_input", lambda: {"session_id": "s1", "cwd": str(tmp_path)})
    cc_recall.handle()
    out_ss = capsys.readouterr().out
    assert '<cross-session-memory source="hebb" count="1">' in out_ss
    assert "[akari_mem]" in out_ss
    assert "Offline Resilience Note" in out_ss

    # UserPromptSubmit with single-char CJK survives Hebb failure
    monkeypatch.setattr(
        cc_recall,
        "read_hook_input",
        lambda: {"session_id": "s1", "prompt": "茶", "cwd": str(tmp_path)},
    )
    cc_recall.handle_prompt()
    out_prompt = capsys.readouterr().out
    assert '<cross-session-memory source="hebb" count="1">' in out_prompt
    assert "用户喜欢每天下午泡一杯茶" in out_prompt


def test_codex_session_start_and_prompt_federated_passthrough(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """Codex SessionStart and UserPromptSubmit share Claude Code's federated recall path."""
    monkeypatch.setenv("HEBB_HOME", str(tmp_path))
    monkeypatch.setattr(cc_recall, "write_audit_event", lambda *_args, **_kwargs: None)

    kb_hit = normalize_akari_record(
        {
            "id": 7,
            "title": "Codex Shared KB",
            "text": "Codex receives federated knowledge hits",
            "tags": "codex",
            "project": "personal",
            "score": 0.86,
        }
    )
    monkeypatch.setattr("hebb.retrieval.federated.search_knowledge_sidecar", lambda *_a, **_kw: [kb_hit])
    monkeypatch.setattr(cc_recall, "get_client", lambda timeout=20: _FakeHebbClient({"results": []}))

    # SessionStart
    monkeypatch.setattr(cc_recall, "read_hook_input", lambda: {"session_id": "cx-1", "cwd": str(tmp_path)})
    codex_recall.handle_session_start()
    out_ss = capsys.readouterr().out
    assert '<cross-session-memory source="hebb" count="1">' in out_ss
    assert "Codex receives federated knowledge hits" in out_ss

    # UserPromptSubmit (including single-char CJK)
    monkeypatch.setattr(
        cc_recall,
        "read_hook_input",
        lambda: {"session_id": "cx-1", "prompt": "茶", "cwd": str(tmp_path)},
    )
    codex_recall.handle_prompt()
    out_prompt = capsys.readouterr().out
    assert '<cross-session-memory source="hebb" count="1">' in out_prompt
    assert "Codex receives federated knowledge hits" in out_prompt


def test_antigravity_observed_recall_hebb_offline_returns_sidecar_hits(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Antigravity _run_observed_recall still returns sidecar hits when Hebb is unreachable or errors."""
    monkeypatch.setenv("HEBB_HOME", str(tmp_path))
    monkeypatch.setattr(agy_hooks, "_log_pre", lambda *_args, **_kwargs: None)

    akari_tech = normalize_akari_record(
        {
            "id": 31,
            "title": "Hebb Sidecar Config",
            "text": "akari_mem sidecar remains available when Hebb is down",
            "tags": "hebb,mcp",
            "project": "claude-code-tools",
            "score": 0.88,
        }
    )
    monkeypatch.setattr(
        agy_hooks,
        "rewrite_query",
        lambda context, prompt, timeout=4.0: RewriteDecision(
            need_memory=True,
            domain="tech_eng",
            query="Hebb sidecar config",
            status="ok",
            elapsed_ms=8.0,
        ),
    )
    monkeypatch.setattr("hebb.retrieval.federated.search_knowledge_sidecar", lambda *_a, **_kw: [akari_tech])
    monkeypatch.setattr(
        agy_hooks,
        "judge_memories",
        lambda context, prompt, pool, max_keep=2, timeout=4.0: JudgeDecision(
            kept_indices=[0],
            topic="Hebb sidecar",
            reason="直接相关",
            status="ok",
            elapsed_ms=7.0,
        ),
    )

    # Case 1: _fast_client returns None (Hebb daemon unreachable)
    monkeypatch.setattr(agy_hooks, "_fast_client", lambda timeout=11.0: None)
    inj_down = agy_hooks._run_observed_recall("Hebb sidecar 怎么配", "", "conv-down", cwd=str(tmp_path))
    msg_down = inj_down["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert "[akari_mem id=akari:31]" in msg_down
    assert "akari_mem sidecar remains available when Hebb is down" in msg_down

    # Case 2: Hebb client connects but /api/v1/search raises ConnectError
    fake_client = MagicMock()
    monkeypatch.setattr(agy_hooks, "_fast_client", lambda timeout=11.0: fake_client)
    monkeypatch.setattr(
        agy_hooks,
        "_fetch_scoped_pair",
        MagicMock(side_effect=httpx.ConnectError("connection reset")),
    )
    inj_err = agy_hooks._run_observed_recall("Hebb sidecar 怎么配", "", "conv-err", cwd=str(tmp_path))
    msg_err = inj_err["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert "[akari_mem id=akari:31]" in msg_err
    assert fake_client.close.called


def test_antigravity_observed_recall_respects_need_memory_false(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Observer LLM need_memory=False is strictly respected without regex override."""
    monkeypatch.setenv("HEBB_HOME", str(tmp_path))
    monkeypatch.setattr(agy_hooks, "_log_pre", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        agy_hooks,
        "rewrite_query",
        lambda context, prompt, timeout=4.0: RewriteDecision(
            need_memory=False,
            domain="any",
            query="",
            status="ok",
            elapsed_ms=6.0,
        ),
    )

    federated_mock = MagicMock()
    judge_mock = MagicMock()
    monkeypatch.setattr(agy_hooks, "federated_recall", federated_mock)
    monkeypatch.setattr(agy_hooks, "judge_memories", judge_mock)

    result = agy_hooks._run_observed_recall(
        "上次那个报错怎么排查来着？算了先继续",
        "User: 刚才聊到测试\nAssistant: 好的",
        "conv-skip",
        cwd=str(tmp_path),
    )

    assert result == {}
    federated_mock.assert_not_called()
    judge_mock.assert_not_called()


def test_antigravity_session_start_hebb_offline_returns_sidecar_hits(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """Antigravity SessionStart still returns sidecar hits via real federated_recall when Hebb is down."""
    monkeypatch.setenv("HEBB_HOME", str(tmp_path))
    monkeypatch.setattr(
        agy_hooks,
        "read_hook_input",
        lambda: {"conversationId": "conv-ss-offline", "cwd": str(tmp_path)},
    )
    monkeypatch.setattr(agy_hooks, "write_audit_event", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(agy_hooks, "_fast_client", lambda timeout=5.0: None)

    kb_hit = normalize_akari_record(
        {
            "id": 22,
            "title": "启动偏好",
            "text": "默认使用简体中文并先跑测试",
            "tags": "pref,workflow",
            "project": "personal",
            "score": 0.76,
        }
    )
    monkeypatch.setattr("hebb.retrieval.federated.search_knowledge_sidecar", lambda *_a, **_kw: [kb_hit])

    agy_hooks.handle_session_start()

    payload = json.loads(capsys.readouterr().out)
    sys_msg = payload["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert '<cross-session-memory source="hebb" count="1">' in sys_msg
    assert "[akari_mem id=akari:22]" in sys_msg
    assert "默认使用简体中文并先跑测试" in sys_msg


def test_sidecar_down_and_corrupt_sqlite_preserves_hebb_hits_across_all_clients(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """Sidecar HTTP outage + corrupt/missing SQLite DB + sidecar exceptions still return Hebb hits across all 3 clients."""
    corrupt_db = tmp_path / "corrupt-akari-mem.db"
    corrupt_db.write_bytes(b"not a valid sqlite database header!!!")
    missing_db = tmp_path / "missing-akari-mem.db"

    monkeypatch.setenv("HEBB_HOME", str(tmp_path))
    monkeypatch.setenv("HEBB_AKARI_MEM_ENABLED", "1")
    monkeypatch.setenv("AKARI_MEM_URL", "http://127.0.0.1:59999")
    monkeypatch.setattr(cc_recall, "write_audit_event", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(agy_hooks, "write_audit_event", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(agy_hooks, "_log_pre", lambda *_args, **_kwargs: None)

    hebb_payload = {
        "results": [
            {
                "score": 0.91,
                "relevance_score": 0.85,
                "memory": {
                    "id": "hebb-survive-1",
                    "partition_id": "mem_semantic",
                    "content": "Hebb core memory survives sidecar failure",
                    "tags": ["hebb"],
                    "metadata": {"session_id": "old-session"},
                },
            }
        ]
    }

    for db_target in (corrupt_db, missing_db):
        monkeypatch.setenv("AKARI_MEM_DB_PATH", str(db_target))

        # 1. Claude Code SessionStart + UserPromptSubmit
        monkeypatch.setattr(cc_recall, "get_client", lambda timeout=20: _FakeHebbClient(hebb_payload))
        monkeypatch.setattr(cc_recall, "read_hook_input", lambda: {"session_id": "cur", "cwd": str(tmp_path)})
        cc_recall.handle()
        assert "Hebb core memory survives sidecar failure" in capsys.readouterr().out

        monkeypatch.setattr(
            cc_recall,
            "read_hook_input",
            lambda: {"session_id": "cur", "prompt": "sidecar resilience check", "cwd": str(tmp_path)},
        )
        cc_recall.handle_prompt()
        assert "Hebb core memory survives sidecar failure" in capsys.readouterr().out

        # 2. Codex SessionStart + UserPromptSubmit
        monkeypatch.setattr(cc_recall, "read_hook_input", lambda: {"session_id": "cur", "cwd": str(tmp_path)})
        codex_recall.handle_session_start()
        assert "Hebb core memory survives sidecar failure" in capsys.readouterr().out

        monkeypatch.setattr(
            cc_recall,
            "read_hook_input",
            lambda: {"session_id": "cur", "prompt": "codex resilience check", "cwd": str(tmp_path)},
        )
        codex_recall.handle_prompt()
        assert "Hebb core memory survives sidecar failure" in capsys.readouterr().out

        # 3. Antigravity SessionStart + PreInvocation (_run_observed_recall)
        monkeypatch.setattr(agy_hooks, "_fast_client", lambda timeout=5.0: _FakeHebbClient(hebb_payload))
        monkeypatch.setattr(
            agy_hooks,
            "read_hook_input",
            lambda: {"conversationId": "agy-cur", "cwd": str(tmp_path)},
        )
        agy_hooks.handle_session_start()
        ss_payload = json.loads(capsys.readouterr().out)
        assert "Hebb core memory survives sidecar failure" in ss_payload["injectSteps"][0]["systemMessage"]["systemMessage"]

        monkeypatch.setattr(
            agy_hooks,
            "rewrite_query",
            lambda context, prompt, timeout=4.0: RewriteDecision(
                need_memory=True,
                domain="tech_eng",
                query="Hebb resilience",
                status="ok",
                elapsed_ms=6.0,
            ),
        )
        monkeypatch.setattr(
            agy_hooks,
            "judge_memories",
            lambda context, prompt, pool, max_keep=2, timeout=4.0: JudgeDecision(
                kept_indices=[0],
                topic="Hebb resilience",
                reason="直接相关",
                status="ok",
                elapsed_ms=5.0,
            ),
        )
        inj = agy_hooks._run_observed_recall("Hebb sidecar 故障隔离", "", "agy-cur", cwd=str(tmp_path))
        assert "Hebb core memory survives sidecar failure" in inj["injectSteps"][0]["systemMessage"]["systemMessage"]

    # 4. Unexpected exception thrown directly by search_knowledge_sidecar still preserves Hebb hits
    monkeypatch.setattr(
        "hebb.retrieval.federated.search_knowledge_sidecar",
        MagicMock(side_effect=RuntimeError("sidecar exploded")),
    )
    monkeypatch.setattr(cc_recall, "get_client", lambda timeout=4.0: _FakeHebbClient(hebb_payload))
    monkeypatch.setattr(
        cc_recall,
        "read_hook_input",
        lambda: {"session_id": "cur", "prompt": "sidecar exception isolation", "cwd": str(tmp_path)},
    )
    cc_recall.handle_prompt()
    assert "Hebb core memory survives sidecar failure" in capsys.readouterr().out


def test_engineering_denylist_and_cwd_propagate_through_all_client_hooks(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """cwd + engineering_denylist in hebb.json filter denied repo KB entries across Claude Code, Codex, and Antigravity."""
    denied_parent = tmp_path / "corp-secret-area"
    nested_repo = denied_parent / "org" / "secret-service"
    (nested_repo / ".git").mkdir(parents=True)
    nested_subdir = nested_repo / "src"
    nested_subdir.mkdir()

    hebb_home = tmp_path / "hebb-home"
    hebb_home.mkdir()
    (hebb_home / "hebb.json").write_text(
        json.dumps({"engineering_denylist": [str(denied_parent)]}),
        encoding="utf-8",
    )

    db_path = tmp_path / "akari-mem.db"
    _create_sidecar_db(
        db_path,
        [
            (1, "Secret Service Deploy", "deployment token rotation architecture notes", "deploy", "secret-service"),
            (2, "Secret Service Keyed", "deployment token rotation keyed repo notes", "deploy", project_key(nested_repo)),
            (3, "Personal Deploy Guide", "deployment token rotation personal checklist", "deploy", "personal"),
        ],
    )

    monkeypatch.setenv("HEBB_HOME", str(hebb_home))
    monkeypatch.setenv("HEBB_AKARI_MEM_ENABLED", "1")
    monkeypatch.setenv("AKARI_MEM_URL", "http://127.0.0.1:59999")
    monkeypatch.setenv("AKARI_MEM_DB_PATH", str(db_path))
    monkeypatch.setattr(cc_recall, "write_audit_event", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(agy_hooks, "write_audit_event", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(agy_hooks, "_log_pre", lambda *_args, **_kwargs: None)

    # 1. Claude Code UserPromptSubmit
    monkeypatch.setattr(cc_recall, "get_client", lambda timeout=4.0: _FakeHebbClient({"results": []}))
    monkeypatch.setattr(
        cc_recall,
        "read_hook_input",
        lambda: {"session_id": "cc-1", "prompt": "deployment token rotation", "cwd": str(nested_subdir)},
    )
    cc_recall.handle_prompt()
    cc_out = capsys.readouterr().out
    assert "Personal Deploy Guide" in cc_out
    assert "Secret Service Deploy" not in cc_out
    assert "Secret Service Keyed" not in cc_out

    # 2. Codex UserPromptSubmit
    codex_recall.handle_prompt()
    codex_out = capsys.readouterr().out
    assert "Personal Deploy Guide" in codex_out
    assert "Secret Service Deploy" not in codex_out
    assert "Secret Service Keyed" not in codex_out

    # 3. Antigravity SessionStart (_run_recall)
    monkeypatch.setattr(agy_hooks, "_fast_client", lambda timeout=5.0: None)
    agy_ss_inj = agy_hooks._run_recall(
        "session_start",
        query="deployment token rotation",
        conversation_id="agy-deny-ss",
        timeout=5.0,
        min_score=0.0,
        min_raw=0.0,
        cwd=str(nested_subdir),
    )
    agy_ss_msg = agy_ss_inj["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert "Personal Deploy Guide" in agy_ss_msg
    assert "Secret Service Deploy" not in agy_ss_msg
    assert "Secret Service Keyed" not in agy_ss_msg

    # 4. Antigravity PreInvocation (_run_observed_recall)
    monkeypatch.setattr(
        agy_hooks,
        "rewrite_query",
        lambda context, prompt, timeout=4.0: RewriteDecision(
            need_memory=True,
            domain="any",
            query="deployment token rotation",
            status="ok",
            elapsed_ms=5.0,
        ),
    )
    seen_judge_pools: list[list[dict[str, Any]]] = []

    def _fake_judge(context: str, prompt: str, pool: list[dict[str, Any]], max_keep: int = 2, timeout: float = 4.0) -> JudgeDecision:
        seen_judge_pools.append(list(pool))
        return JudgeDecision(kept_indices=[0], topic="deploy", reason="relevant", status="ok", elapsed_ms=4.0)

    monkeypatch.setattr(agy_hooks, "judge_memories", _fake_judge)
    agy_pre_inj = agy_hooks._run_observed_recall("deployment token rotation", "", "agy-deny-pre", cwd=str(nested_subdir))
    assert len(seen_judge_pools) == 1
    assert [item["memory"]["id"] for item in seen_judge_pools[0]] == ["akari:3"]
    agy_pre_msg = agy_pre_inj["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert "Personal Deploy Guide" in agy_pre_msg
    assert "Secret Service Deploy" not in agy_pre_msg
    assert "Secret Service Keyed" not in agy_pre_msg


def test_claude_code_session_dominant_drops_hebb_but_emits_sidecar_and_audits(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """When current session dominates Hebb hits while sidecar returns hits, drop Hebb, emit sidecar, and audit cleanly."""
    audit_events: list[tuple[str, dict[str, Any]]] = []
    monkeypatch.setenv("HEBB_HOME", str(tmp_path))
    monkeypatch.setenv("HEBB_AKARI_MEM_ENABLED", "1")
    monkeypatch.setattr(cc_recall, "write_audit_event", lambda ev, payload: audit_events.append((ev, payload)))

    hebb_payload = {
        "results": [
            {
                "score": 0.96,
                "memory": {
                    "id": "cur-1",
                    "partition_id": "mem_hippocampus",
                    "content": "Active session turn dominating top-1",
                    "tags": [],
                    "metadata": {"session_id": "s1"},
                },
            },
            {
                "score": 0.62,
                "memory": {
                    "id": "old-weak",
                    "partition_id": "mem_semantic",
                    "content": "Weak older Hebb memory that should be suppressed",
                    "tags": [],
                    "metadata": {"session_id": "other"},
                },
            },
        ]
    }
    kb_hit = normalize_akari_record(
        {
            "id": 55,
            "title": "Sidecar Reference",
            "text": "Authoritative KB note that must still render",
            "tags": "kb",
            "project": "personal",
            "score": 0.84,
        }
    )

    monkeypatch.setattr(cc_recall, "get_client", lambda timeout=4.0: _FakeHebbClient(hebb_payload))
    monkeypatch.setattr("hebb.retrieval.federated.search_knowledge_sidecar", lambda *_a, **_kw: [kb_hit])
    monkeypatch.setattr(
        cc_recall,
        "read_hook_input",
        lambda: {"session_id": "s1", "prompt": "continue debugging current topic", "cwd": str(tmp_path)},
    )

    cc_recall.handle_prompt()
    out = capsys.readouterr().out
    assert "Authoritative KB note that must still render" in out
    assert "Weak older Hebb memory that should be suppressed" not in out
    assert "Active session turn dominating top-1" not in out
    assert '<cross-session-memory source="hebb" count="1">' in out

    assert len(audit_events) == 1
    ev, payload = audit_events[0]
    assert ev == "pre_invocation"
    assert payload["outcome"] == "injected"
    assert payload["hebb_count"] == 0
    assert payload["kb_count"] == 1
    assert payload["hebb_down"] is False
    assert payload["hebb_suppressed"] == "session_dominant"


def test_hook_timeouts_aligned_with_federated_recall_and_explicit_override(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Hooks pass aligned timeout budgets to both Hebb client and federated_recall, honoring explicit hebb.json caps."""
    monkeypatch.setenv("HEBB_HOME", str(tmp_path))
    monkeypatch.setenv("HEBB_AKARI_MEM_ENABLED", "1")
    monkeypatch.setattr(cc_recall, "write_audit_event", lambda *_a, **_kw: None)
    monkeypatch.setattr(agy_hooks, "write_audit_event", lambda *_a, **_kw: None)
    monkeypatch.setattr(agy_hooks, "_log_pre", lambda *_a, **_kw: None)

    recorded: list[tuple[str, float | None, float | None]] = []

    def _spy_federated(
        label: str,
        client_timeouts: list[float],
    ) -> Any:
        def _inner(
            query: str,
            *,
            hebb_fetcher: Any,
            settings: Any,
            cwd: Any = None,
            limit: int = 5,
            timeout: float | None = None,
        ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
            hebb_fetcher()
            recorded.append((label, client_timeouts[-1], timeout))
            return [], []

        return _inner

    # 1. Default hebb.json (no explicit federated_timeout_seconds): aligned to hook budgets (4.0, 20.0, 5.0, 11.0).
    cc_timeouts: list[float] = []
    monkeypatch.setattr(
        cc_recall,
        "get_client",
        lambda timeout=10.0: (cc_timeouts.append(float(timeout)), _FakeHebbClient({"results": []}))[1],
    )
    monkeypatch.setattr(cc_recall, "federated_recall", _spy_federated("cc_prompt", cc_timeouts))
    monkeypatch.setattr(cc_recall, "read_hook_input", lambda: {"session_id": "s1", "prompt": "align prompt timeout"})
    cc_recall.handle_prompt()

    monkeypatch.setattr(cc_recall, "federated_recall", _spy_federated("cc_session_start", cc_timeouts))
    monkeypatch.setattr(cc_recall, "read_hook_input", lambda: {"session_id": "s1"})
    cc_recall.handle()

    agy_timeouts: list[float] = []
    monkeypatch.setattr(
        agy_hooks,
        "_fast_client",
        lambda timeout=5.0: (agy_timeouts.append(float(timeout)), None)[1],
    )
    monkeypatch.setattr(agy_hooks, "federated_recall", _spy_federated("agy_session_start", agy_timeouts))
    agy_hooks._run_recall("session_start", "pref", "conv-1", timeout=5.0)

    monkeypatch.setattr(
        agy_hooks,
        "rewrite_query",
        lambda context, prompt, timeout=4.0: RewriteDecision(
            need_memory=True,
            domain="tech_eng",
            query="align observed timeout",
            status="ok",
            elapsed_ms=3.0,
        ),
    )
    monkeypatch.setattr(agy_hooks, "federated_recall", _spy_federated("agy_observed", agy_timeouts))
    agy_hooks._run_observed_recall("align observed timeout", "", "conv-1")

    assert recorded == [
        ("cc_prompt", 4.0, 4.0),
        ("cc_session_start", 20.0, 20.0),
        ("agy_session_start", 5.0, 5.0),
        ("agy_observed", 11.0, 11.0),
    ]

    # 2. Explicit federated_timeout_seconds in hebb.json caps BOTH Hebb client and federated_recall together.
    (tmp_path / "hebb.json").write_text(json.dumps({"federated_timeout_seconds": 1.8}), encoding="utf-8")
    recorded.clear()
    monkeypatch.setattr(cc_recall, "federated_recall", _spy_federated("cc_prompt_capped", cc_timeouts))
    monkeypatch.setattr(cc_recall, "read_hook_input", lambda: {"session_id": "s1", "prompt": "explicit cap check"})
    cc_recall.handle_prompt()
    assert recorded == [("cc_prompt_capped", 1.8, 1.8)]


def test_claude_code_get_client_prompt_hook_uses_fast_probe_not_ensure_service(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prompt-budget get_client(timeout<=5) uses a fast /health probe and never invokes 15s ensure_service_running."""
    ensure_calls: list[dict[str, float]] = []
    probe_calls: list[tuple[str | None, float]] = []

    monkeypatch.setattr(cc_client, "resolve_base_url", lambda: "http://127.0.0.1:58321")
    monkeypatch.setattr(
        cc_client,
        "is_server_running",
        lambda url=None, *, timeout=3.0: (probe_calls.append((url, timeout)), False)[1],
    )
    monkeypatch.setattr(
        cc_client,
        "ensure_service_running",
        lambda *, wait_seconds=15.0, probe_timeout=3.0: (
            ensure_calls.append({"wait_seconds": wait_seconds, "probe_timeout": probe_timeout}),
            False,
        )[1],
    )

    with pytest.raises(httpx.ConnectError):
        cc_client.get_client(timeout=4.0)
    assert ensure_calls == []
    assert probe_calls == [("http://127.0.0.1:58321", 0.5)]

    # SessionStart / Stop budget (timeout=20.0) bounds ensure_service_running wait to <= 10.0s.
    with pytest.raises(httpx.ConnectError):
        cc_client.get_client(timeout=20.0)
    assert ensure_calls == [{"wait_seconds": 10.0, "probe_timeout": 1.0}]


def test_audit_logging_preserves_service_down_and_per_source_telemetry(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Audit events preserve skipped_service_down / service_down and record hebb_count, kb_count, and hebb_down."""
    monkeypatch.setenv("HEBB_HOME", str(tmp_path))
    monkeypatch.setenv("HEBB_AKARI_MEM_ENABLED", "1")

    kb_hit = normalize_akari_record(
        {
            "id": 99,
            "title": "Telemetry KB Hit",
            "text": "Sidecar note used during Hebb outage",
            "tags": "hebb",
            "project": "claude-code-tools",
            "score": 0.9,
        }
    )

    # 1. Antigravity _run_recall: Hebb down + empty KB -> skipped_service_down
    agy_events: list[tuple[str, dict[str, Any]]] = []
    monkeypatch.setattr(agy_hooks, "write_audit_event", lambda ev, payload: agy_events.append((ev, payload)))
    monkeypatch.setattr(agy_hooks, "_fast_client", lambda timeout=5.0: None)
    monkeypatch.setattr("hebb.retrieval.federated.search_knowledge_sidecar", lambda *_a, **_kw: [])
    assert agy_hooks._run_recall("session_start", "pref", "c1", timeout=5.0) == {}
    assert agy_events[-1][1]["decision"] == "skipped_service_down"
    assert agy_events[-1][1]["hebb_down"] is True
    assert agy_events[-1][1]["hebb_count"] == 0
    assert agy_events[-1][1]["kb_count"] == 0

    # 2. Antigravity _run_recall: Hebb down + KB hit -> injected with hebb_down=True, kb_count=1
    monkeypatch.setattr("hebb.retrieval.federated.search_knowledge_sidecar", lambda *_a, **_kw: [kb_hit])
    inj = agy_hooks._run_recall("session_start", "pref", "c2", timeout=5.0, min_score=0.0, min_raw=0.0)
    assert inj
    assert agy_events[-1][1]["decision"] == "injected"
    assert agy_events[-1][1]["hebb_down"] is True
    assert agy_events[-1][1]["hebb_count"] == 0
    assert agy_events[-1][1]["kb_count"] == 1

    # 3. Antigravity _run_observed_recall: Hebb down + empty KB -> skipped_service_down
    pre_events: list[tuple[str, str, dict[str, Any]]] = []
    monkeypatch.setattr(
        agy_hooks,
        "_log_pre",
        lambda conv, decision, **extra: pre_events.append((conv, decision, extra)),
    )
    monkeypatch.setattr(
        agy_hooks,
        "rewrite_query",
        lambda context, prompt, timeout=4.0: RewriteDecision(
            need_memory=True,
            domain="tech_eng",
            query="telemetry outage check",
            status="ok",
            elapsed_ms=5.0,
        ),
    )
    monkeypatch.setattr("hebb.retrieval.federated.search_knowledge_sidecar", lambda *_a, **_kw: [])
    assert agy_hooks._run_observed_recall("telemetry outage check", "", "c3") == {}
    assert pre_events[-1][1] == "skipped_service_down"
    assert pre_events[-1][2]["hebb_down"] is True
    assert pre_events[-1][2]["hebb_count"] == 0
    assert pre_events[-1][2]["kb_count"] == 0

    # 4. Antigravity _run_observed_recall: Hebb down + KB hit -> injected with per-source counts
    monkeypatch.setattr("hebb.retrieval.federated.search_knowledge_sidecar", lambda *_a, **_kw: [kb_hit])
    monkeypatch.setattr(
        agy_hooks,
        "judge_memories",
        lambda context, prompt, pool, max_keep=2, timeout=4.0: JudgeDecision(
            kept_indices=[0],
            topic="telemetry",
            reason="relevant",
            status="ok",
            elapsed_ms=4.0,
        ),
    )
    assert agy_hooks._run_observed_recall("telemetry outage check", "", "c4")
    assert pre_events[-1][1] == "injected"
    assert pre_events[-1][2]["hebb_down"] is True
    assert pre_events[-1][2]["hebb_count"] == 0
    assert pre_events[-1][2]["kb_count"] == 1

    # 5. Claude Code _recall_and_print: Hebb down + empty KB -> outcome="service_down"
    cc_events: list[tuple[str, dict[str, Any]]] = []
    monkeypatch.setattr(cc_recall, "write_audit_event", lambda ev, payload: cc_events.append((ev, payload)))
    monkeypatch.setattr(
        cc_recall,
        "get_client",
        lambda timeout=4.0: (_ for _ in ()).throw(httpx.ConnectError("daemon offline")),
    )
    monkeypatch.setattr("hebb.retrieval.federated.search_knowledge_sidecar", lambda *_a, **_kw: [])
    monkeypatch.setattr(cc_recall, "read_hook_input", lambda: {"session_id": "s1", "prompt": "check daemon outage"})
    cc_recall.handle_prompt()
    assert cc_events[-1][0] == "pre_invocation"
    assert cc_events[-1][1]["outcome"] == "service_down"
    assert cc_events[-1][1]["hebb_down"] is True
    assert cc_events[-1][1]["hebb_count"] == 0
    assert cc_events[-1][1]["kb_count"] == 0

    # 6. Claude Code _recall_and_print: Hebb down + KB hit -> outcome="injected", hebb_down=True, kb_count=1
    monkeypatch.setattr("hebb.retrieval.federated.search_knowledge_sidecar", lambda *_a, **_kw: [kb_hit])
    cc_recall.handle_prompt()
    assert cc_events[-1][1]["outcome"] == "injected"
    assert cc_events[-1][1]["hebb_down"] is True
    assert cc_events[-1][1]["hebb_count"] == 0
    assert cc_events[-1][1]["kb_count"] == 1

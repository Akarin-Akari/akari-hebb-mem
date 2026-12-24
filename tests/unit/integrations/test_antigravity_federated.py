"""Tests for Antigravity federated recall (hebb + read-only akari-mem) and domain gating."""

from __future__ import annotations

import json
import math
import sqlite3
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from hebb.integrations.antigravity.akari_mem import (
    _resolve_adapter_settings,
    normalize_akari_record,
    search_akari_mem,
)
from hebb.integrations.antigravity.hooks import (
    _format_memory_injection,
    _merge_federated_candidates,
    _run_observed_recall,
)
from hebb.integrations.antigravity.observer import (
    JudgeDecision,
    RewriteDecision,
    infer_memory_domain,
    is_domain_compatible,
)


def _build_temp_akari_db(db_path: Path) -> None:
    conn = sqlite3.connect(db_path)
    conn.execute(
        "CREATE TABLE memories ("
        "id INTEGER PRIMARY KEY, title TEXT NOT NULL, text TEXT NOT NULL, "
        "tags TEXT DEFAULT '', project TEXT DEFAULT '', source TEXT DEFAULT 'manual', "
        "created_at TEXT DEFAULT '', updated_at TEXT DEFAULT '')"
    )
    conn.execute(
        "CREATE VIRTUAL TABLE memories_fts USING fts5(title, text, tags, project, content=memories, content_rowid=id)"
    )
    rows = [
        (1, "Hebb 检索优化方案", "去掉相对归一化改为对数融合公式", "hebb,rerank", "claude-code-tools"),
        (2, "乐宜收仲裁裁决书", "被申请人应支付违法解除赔偿金", "仲裁,裁决", "乐宜收仲裁"),
        (3, "求职背调注意事项", "面试复盘与背景调查核验清单", "面试,背调", "求职2026"),
    ]
    for mid, title, text, tags, project in rows:
        conn.execute(
            "INSERT INTO memories (id, title, text, tags, project) VALUES (?, ?, ?, ?, ?)",
            (mid, title, text, tags, project),
        )
        conn.execute(
            "INSERT INTO memories_fts (rowid, title, text, tags, project) VALUES (?, ?, ?, ?, ?)",
            (mid, title, text, tags, project),
        )
    conn.commit()
    conn.close()


def test_akari_record_domain_inference_and_isolation() -> None:
    legal_rec = normalize_akari_record(
        {
            "id": 10,
            "title": "裁决要点",
            "text": "关于裁决书执行阶段的关键时间节点",
            "tags": "执行,时间线",
            "project": "乐宜收仲裁",
        }
    )
    domain, proj = infer_memory_domain(legal_rec["memory"])
    assert domain == "legal_leyishou"
    assert proj == "乐宜收仲裁"
    assert is_domain_compatible("tech_eng", legal_rec["memory"]) is False
    assert is_domain_compatible("legal_leyishou", legal_rec["memory"]) is True

    job_rec = normalize_akari_record(
        {
            "id": 11,
            "title": "面经整理",
            "text": "系统设计考察点",
            "tags": "系统设计",
            "project": "求职2026",
        }
    )
    assert infer_memory_domain(job_rec["memory"])[0] == "career_job"
    assert is_domain_compatible("tech_eng", job_rec["memory"]) is False


def test_akari_direct_deep_sidecar_without_npz_cache(tmp_path: Path, monkeypatch) -> None:
    db_file = tmp_path / "akari-mem.db"
    _build_temp_akari_db(db_file)
    monkeypatch.setenv("HEBB_HOME", str(tmp_path))
    monkeypatch.setenv("HEBB_AKARI_MEM_ENABLED", "1")
    monkeypatch.setenv("AKARI_MEM_URL", "http://127.0.0.1:37801")
    monkeypatch.setenv("AKARI_MEM_DB_PATH", str(db_file))

    fake_response = MagicMock()
    fake_response.status_code = 200
    fake_response.json.return_value = [
        {
            "id": 1,
            "title": "Hebb 检索优化方案",
            "text": "去掉相对归一化改为对数融合公式",
            "tags": "hebb,rerank",
            "project": "claude-code-tools",
            "rerank_score": 0.96,
        }
    ]
    fake_client = MagicMock()
    fake_client.__enter__.return_value = fake_client
    fake_client.__exit__.return_value = False
    fake_client.get.return_value = fake_response

    with patch("hebb.retrieval.federated.httpx.Client", return_value=fake_client):
        results = search_akari_mem("纯同义语义查询不命中关键字", limit=2, hebb_url="http://127.0.0.1:8321")

    assert len(results) == 1
    assert results[0]["memory"]["id"] == "akari:1"
    # Post-sigmoid probability from LocalReranker must not be double-sigmoided.
    assert results[0]["score"] == pytest.approx(0.96)
    assert 0.0 <= results[0]["score"] <= 1.0
    assert results[0]["source"] == "akari_mem"
    assert not list(tmp_path.rglob("*.npz"))


def test_akari_search_http_fallback_to_sqlite(tmp_path: Path, monkeypatch) -> None:
    db_file = tmp_path / "akari-mem.db"
    _build_temp_akari_db(db_file)
    monkeypatch.setenv("HEBB_HOME", str(tmp_path))
    monkeypatch.setenv("HEBB_AKARI_MEM_ENABLED", "1")
    monkeypatch.setenv("AKARI_MEM_URL", "http://127.0.0.1:59999")
    monkeypatch.setenv("AKARI_MEM_DB_PATH", str(db_file))

    results = search_akari_mem("Hebb rerank 优化", limit=3, http_timeout=0.1, hebb_url="http://127.0.0.1:59998")
    assert len(results) >= 1
    assert results[0]["memory"]["partition_id"] == "akari_mem"
    assert results[0]["memory"]["project"] == "claude-code-tools"
    assert results[0]["memory"]["tags"] == ["hebb", "rerank"]
    assert not list(tmp_path.rglob("*.npz"))


def test_merge_federated_candidates_dedup_and_quota() -> None:
    hebb_pool = [
        {"score": 0.9, "memory": {"content": "Hebb 检索优化方案 去掉相对归一化", "partition_id": "mem_procedural"}},
        {"score": 0.85, "memory": {"content": "Hebb second item unique", "partition_id": "mem_semantic"}},
        {"score": 0.8, "memory": {"content": "Hebb third item", "partition_id": "mem_semantic"}},
    ]
    akari_pool = [
        {"score": 0.6, "memory": {"content": "Hebb 检索优化方案 去掉相对归一化", "partition_id": "akari_mem"}},
        {"score": 0.6, "memory": {"content": "Akari unique knowledge item", "partition_id": "akari_mem"}},
    ]
    merged = _merge_federated_candidates(hebb_pool, akari_pool, max_total=4, per_source_quota=2)
    contents = [m["memory"]["content"] for m in merged]
    assert len(merged) == 4
    assert "Akari unique knowledge item" in contents
    assert contents.count("Hebb 检索优化方案 去掉相对归一化") == 1


def test_observed_recall_passes_akari_through_domain_and_judge(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HEBB_HOME", str(tmp_path))
    monkeypatch.setenv("HEBB_AKARI_MEM_ENABLED", "1")
    fake_client = MagicMock()
    akari_legal = normalize_akari_record(
        {"id": 2, "title": "裁决", "text": "乐宜收裁决书", "tags": "仲裁", "project": "乐宜收仲裁"}
    )
    akari_tech = normalize_akari_record(
        {"id": 1, "title": "Hebb 检索", "text": "对数融合公式", "tags": "hebb", "project": "claude-code-tools"}
    )

    with (
        patch("hebb.integrations.antigravity.hooks._fast_client", return_value=fake_client),
        patch(
            "hebb.integrations.antigravity.hooks.rewrite_query",
            return_value=RewriteDecision(need_memory=True, domain="tech_eng", query="Hebb 检索公式", status="ok", elapsed_ms=10.0),
        ),
        patch("hebb.integrations.antigravity.hooks._fetch_scoped_pair", return_value=([], [])),
        patch("hebb.retrieval.federated.search_knowledge_sidecar", return_value=[akari_legal, akari_tech]),
        patch(
            "hebb.integrations.antigravity.hooks.judge_memories",
            return_value=JudgeDecision(kept_indices=[0], topic="Hebb检索", reason="直接相关", status="ok", elapsed_ms=12.0),
        ) as mock_judge,
        patch("hebb.integrations.antigravity.hooks._log_pre"),
    ):
        injection = _run_observed_recall("Hebb 检索公式怎么改的", "", "conv-1")

    # legal_leyishou item must be dropped by is_domain_compatible before judge_memories
    judge_pool = mock_judge.call_args.args[2]
    assert len(judge_pool) == 1
    assert judge_pool[0]["memory"]["id"] == "akari:1"
    sys_msg = injection["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert "[akari_mem id=akari:1]" in sys_msg
    assert "对数融合公式" in sys_msg


def test_progressive_disclosure_medium_full_and_long_window() -> None:
    medium_text = "周报正文：" + ("工作推进正常。\n" * 60)  # ~500-900 chars, well under 2500
    med_res = [
        {
            "score": 0.9,
            "relevance_score": 0.9,
            "memory": {"id": "mem_1", "partition_id": "mem_episodic", "content": medium_text, "tags": ["weekly"]},
        }
    ]
    med_inj = _format_memory_injection(med_res, query="周报", min_score=0.0, min_raw=0.0)
    med_msg = med_inj["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert medium_text.strip() in med_msg
    assert "truncated:" not in med_msg

    head = "# 2026年度技术架构长文\n开头导语概述背景。\n"
    filler = ("无关填充段落内容用于模拟超长文档中间部分。\n" * 160)
    tail_hit = "\n核心结论：RocketMQ 事务消息采用半消息二阶段提交机制。\n" + ("补充细节。\n" * 20)
    long_text = head + filler + tail_hit
    assert len(long_text) > 2500

    long_res = [
        {
            "score": 0.92,
            "relevance_score": 0.92,
            "memory": {"id": "akari:88", "partition_id": "akari_mem", "content": long_text, "tags": ["arch"]},
        }
    ]
    long_inj = _format_memory_injection(long_res, query="RocketMQ 事务消息", min_score=0.0, min_raw=0.0)
    long_msg = long_inj["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert "# 2026年度技术架构长文" in long_msg
    assert "RocketMQ 事务消息采用半消息二阶段提交机制" in long_msg
    assert "id=akari:88" in long_msg
    assert f"truncated: {len(long_text.strip())} chars total" in long_msg


def test_negative_rerank_logit_survives_memory_injection() -> None:
    # A negative raw cross-encoder logit (e.g. -0.3) must sigmoid-map to > 0 so
    # _format_memory_injection(min_score=0.0, min_raw=0.0) never silently drops it.
    rec = normalize_akari_record(
        {
            "id": 77,
            "title": "Negative Logit Hit",
            "text": "Cross-encoder logit -0.3 corresponds to ~0.43 sigmoid relevance",
            "tags": "rerank",
            "project": "claude-code-tools",
            "rerank_score": -0.3,
        }
    )
    assert 0.4 < rec["score"] < 0.45
    assert rec["relevance_score"] == rec["score"]

    inj = _format_memory_injection([rec], query="Cross-encoder logit", min_score=0.0, min_raw=0.0)
    assert inj, "Normalized negative-logit hit must not be dropped by _format_memory_injection"
    sys_msg = inj["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert "[akari_mem id=akari:77]" in sys_msg
    assert "Cross-encoder logit -0.3" in sys_msg


@pytest.mark.parametrize("disabled_val", ["0", "false", "NO"])
def test_resolve_adapter_settings_disabled_via_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, disabled_val: str
) -> None:
    monkeypatch.setenv("HEBB_HOME", str(tmp_path))
    monkeypatch.setenv("HEBB_AKARI_MEM_ENABLED", disabled_val)
    monkeypatch.delenv("AKARI_MEM_URL", raising=False)
    monkeypatch.delenv("AKARI_MEM_DB_PATH", raising=False)

    enabled, _settings = _resolve_adapter_settings()
    assert enabled is False

    with patch("hebb.integrations.antigravity.akari_mem.search_knowledge_sidecar") as mock_search:
        assert search_akari_mem("anything") == []
    mock_search.assert_not_called()


def test_observed_recall_drops_low_score_akari_noise_before_judge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Near-zero KB hits (1.6e-5) must be dropped by observer floor before invoking judge_memories."""
    monkeypatch.setenv("HEBB_HOME", str(tmp_path))
    monkeypatch.setenv("HEBB_AKARI_MEM_ENABLED", "1")
    noise_kb = normalize_akari_record(
        {"id": 2, "title": "无关规格", "text": "Doris 部署规范", "project": "ops", "rerank_score": 1.6e-5}
    )
    assert noise_kb["score"] == pytest.approx(1.6e-5)

    with (
        patch("hebb.integrations.antigravity.hooks._fast_client", return_value=MagicMock()),
        patch(
            "hebb.integrations.antigravity.hooks.rewrite_query",
            return_value=RewriteDecision(need_memory=True, domain="tech_eng", query="茶", status="ok", elapsed_ms=10.0),
        ),
        patch("hebb.integrations.antigravity.hooks._fetch_scoped_pair", return_value=([], [])),
        patch("hebb.retrieval.federated.search_knowledge_sidecar", return_value=[noise_kb]),
        patch("hebb.integrations.antigravity.hooks.judge_memories") as mock_judge,
        patch("hebb.integrations.antigravity.hooks._log_pre"),
    ):
        injection = _run_observed_recall("茶", "", "conv-noise")

    assert injection == {}
    mock_judge.assert_not_called()


def test_resolve_adapter_settings_hebb_json_overrides_and_env_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HEBB_HOME", str(tmp_path))
    monkeypatch.setenv("HEBB_AKARI_MEM_ENABLED", "1")
    monkeypatch.delenv("AKARI_MEM_URL", raising=False)
    monkeypatch.delenv("AKARI_MEM_DB_PATH", raising=False)

    cfg_path = tmp_path / "hebb.json"
    cfg_path.write_text(
        json.dumps(
            {
                "akari_mem_enabled": False,
                "akari_mem_url": "http://127.0.0.1:41234",
                "akari_mem_db_path": str(tmp_path / "from-json.db"),
                "excluded_knowledge_projects": ["corp-secret"],
                "engineering_denylist": [str(tmp_path / "denied")],
            }
        ),
        encoding="utf-8",
    )

    enabled, settings = _resolve_adapter_settings()
    assert enabled is False
    assert settings.akari_mem_url == "http://127.0.0.1:41234"
    assert settings.akari_mem_db_path == str(tmp_path / "from-json.db")
    assert settings.excluded_knowledge_projects == ["corp-secret"]
    assert settings.engineering_denylist == [str(tmp_path / "denied")]
    assert settings.home_dir == tmp_path.resolve()

    # Env vars AKARI_MEM_URL and AKARI_MEM_DB_PATH override hebb.json values.
    monkeypatch.setenv("AKARI_MEM_URL", "http://127.0.0.1:49999")
    monkeypatch.setenv("AKARI_MEM_DB_PATH", str(tmp_path / "from-env.db"))
    _, settings_env = _resolve_adapter_settings()
    assert settings_env.akari_mem_url == "http://127.0.0.1:49999"
    assert settings_env.akari_mem_db_path == str(tmp_path / "from-env.db")


@pytest.mark.parametrize("bad_json", ["{malformed", "[]", "null", "42", '"just-a-string"'])
def test_resolve_adapter_settings_malformed_and_nondict_hebb_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_json: str
) -> None:
    db_file = tmp_path / "akari-mem.db"
    _build_temp_akari_db(db_file)
    (tmp_path / "hebb.json").write_text(bad_json, encoding="utf-8")

    monkeypatch.setenv("HEBB_HOME", str(tmp_path))
    monkeypatch.setenv("HEBB_AKARI_MEM_ENABLED", "1")
    monkeypatch.setenv("AKARI_MEM_URL", "http://127.0.0.1:59999")
    monkeypatch.setenv("AKARI_MEM_DB_PATH", str(db_file))

    enabled, settings = _resolve_adapter_settings()
    assert enabled is True
    assert settings.home_dir == tmp_path.resolve()
    assert settings.akari_mem_url == "http://127.0.0.1:59999"
    assert settings.akari_mem_db_path == str(db_file)

    # Direct search_akari_mem must still succeed without crashing on non-dict/malformed hebb.json.
    hits = search_akari_mem("Hebb rerank", limit=3, http_timeout=0.05)
    assert len(hits) >= 1
    assert hits[0]["memory"]["id"] == "akari:1"

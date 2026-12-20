"""Unit tests for structured JSONL audit log trail."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from hebb.utils import audit_log


def test_write_audit_event_writes_structured_utc_jsonl(tmp_path: Path) -> None:
    audit_log.write_audit_event("search", {"query": "hello", "count": 2}, home=tmp_path)

    log_file = tmp_path / "logs" / "search_audit.jsonl"
    assert log_file.is_file()
    lines = log_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1

    rec = json.loads(lines[0])
    assert rec["event"] == "search"
    assert rec["pid"] == os.getpid()
    assert rec["payload"] == {"query": "hello", "count": 2}
    # UTC ISO-8601 timestamp
    assert rec["ts"].endswith("Z") or rec["ts"].endswith("+00:00")


def test_write_audit_event_rotates_single_generation_above_5mb(tmp_path: Path) -> None:
    log_file = tmp_path / "logs" / "search_audit.jsonl"
    log_file.parent.mkdir(parents=True, exist_ok=True)
    log_file.write_bytes(b"x" * (5 * 1024 * 1024 + 16))

    audit_log.write_audit_event("pre_invocation", {"outcome": "ok"}, home=tmp_path)

    rotated = tmp_path / "logs" / "search_audit.jsonl.1"
    assert rotated.is_file()
    assert rotated.stat().st_size > 5 * 1024 * 1024
    new_lines = log_file.read_text(encoding="utf-8").splitlines()
    assert len(new_lines) == 1
    assert json.loads(new_lines[0])["event"] == "pre_invocation"


def test_write_audit_event_never_raises_on_io_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Passing a file path as home forces mkdir/open to fail; must fail open silently.
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("occupied", encoding="utf-8")
    audit_log.write_audit_event("stop", {"turn": 1}, home=blocker)


def test_summarize_hits_handles_dicts_and_objects() -> None:
    dict_hit = {
        "memory": {"id": "m1", "partition_id": "mem_semantic", "content": "Line one\nLine two"},
        "score": 0.91234,
        "relevance_score": 0.87654,
    }
    obj_hit = SimpleNamespace(
        memory=SimpleNamespace(id="m2", partition_id="mem_episodic", content="Obj line"),
        score=0.5,
        relevance_score=0.4,
    )
    summary = audit_log.summarize_hits([dict_hit, obj_hit], limit=5)
    assert len(summary) == 2
    assert summary[0]["id"] == "m1"
    assert summary[0]["title"] == "Line one"
    assert summary[0]["score"] == 0.9123
    assert summary[1]["id"] == "m2"
    assert summary[1]["title"] == "Obj line"

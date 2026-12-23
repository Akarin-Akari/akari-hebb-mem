"""Shared isolation fixtures for integration-hook unit tests.

Ensures hook unit tests never contact live host daemons (e.g. akari-mem on
127.0.0.1:37801), never read live ``~/.hebb`` / ``~/.akari-hebb-mem`` state,
and never append synthetic test records to live ``~/.hebb/logs/search_audit.jsonl``.
"""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _isolate_hook_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("HEBB_HOME", str(tmp_path / "hebb-home"))
    monkeypatch.setenv("AHM_HOME", str(tmp_path / "ahm-home"))
    monkeypatch.setenv("AKARI_MEM_HOME", str(tmp_path / "akari-mem-home"))
    monkeypatch.setenv("AKARI_MEM_URL", "http://127.0.0.1:59999")
    monkeypatch.setenv("HEBB_AKARI_MEM_ENABLED", "1")
    monkeypatch.delenv("AKARI_MEM_DB_PATH", raising=False)
    monkeypatch.delenv("AKARI_MEM_DATA_DIR", raising=False)
    monkeypatch.delenv("HEBB_URL", raising=False)

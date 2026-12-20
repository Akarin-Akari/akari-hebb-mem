"""Unit tests for Claude Code install/uninstall npm-shim defense and settings guards."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from hebb.integrations.claude_code import install, uninstall


def test_load_settings_handles_empty_corrupt_and_non_object(tmp_path: Path) -> None:
    empty = tmp_path / "empty.json"
    empty.write_text("", encoding="utf-8")
    assert install._load_settings(empty) == {}

    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text("{not json", encoding="utf-8")
    assert install._load_settings(corrupt) == {}

    arr = tmp_path / "array.json"
    arr.write_text("[1, 2, 3]", encoding="utf-8")
    assert install._load_settings(arr) == {}


def test_install_degrades_to_settings_json_when_npm_shim_writes_elsewhere(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    settings_path = tmp_path / ".claude" / "settings.json"
    settings_path.parent.mkdir(parents=True, exist_ok=True)
    # 0-byte settings file + npm shim claude executable that exits 0 without writing .mcp.json
    settings_path.write_text("", encoding="utf-8")

    fake_shim = tmp_path / "node_modules" / ".bin" / "claude.cmd"
    fake_shim.parent.mkdir(parents=True, exist_ok=True)
    fake_shim.write_text("@echo off\n", encoding="utf-8")

    monkeypatch.setattr(install.shutil, "which", lambda _name: str(fake_shim))
    monkeypatch.setattr(
        install.subprocess,
        "run",
        lambda *_args, **_kwargs: subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr=""),
    )
    monkeypatch.setattr(install, "hebb_command", lambda: ["/usr/local/bin/hebb"])
    monkeypatch.setattr(install, "hebb_mcp_command", lambda: ["/usr/local/bin/hebb-mcp"])

    install.handle("project")

    saved = json.loads(settings_path.read_text(encoding="utf-8"))
    assert "hebb" in saved["mcpServers"]
    assert "SessionStart" in saved["hooks"]
    assert "UserPromptSubmit" in saved["hooks"]
    assert "Stop" in saved["hooks"]


def test_uninstall_removes_legacy_shim_hook_paths_and_keeps_other_hooks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    settings_path = tmp_path / ".claude" / "settings.json"
    settings_path.parent.mkdir(parents=True, exist_ok=True)
    settings_path.write_text(
        json.dumps(
            {
                "hooks": {
                    "SessionStart": [
                        {
                            "matcher": "",
                            "hooks": [
                                {"type": "command", "command": r'"C:\Users\me\AppData\Roaming\npm\hebb.cmd" claude-code recall'},
                                {"type": "command", "command": "/usr/local/bin/other-tool run"},
                            ],
                        }
                    ],
                    "Stop": [
                        {
                            "matcher": "",
                            "hooks": [
                                {"type": "command", "command": "/opt/node_modules/.bin/hebb claude-code stop"},
                            ],
                        }
                    ],
                },
                "mcpServers": {"hebb": {"type": "stdio", "command": "/usr/local/bin/hebb-mcp"}},
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(uninstall.shutil, "which", lambda _name: None)
    uninstall.handle("project")

    saved = json.loads(settings_path.read_text(encoding="utf-8"))
    assert "Stop" not in saved["hooks"]
    assert len(saved["hooks"]["SessionStart"]) == 1
    remaining_cmds = [h["command"] for h in saved["hooks"]["SessionStart"][0]["hooks"]]
    assert remaining_cmds == ["/usr/local/bin/other-tool run"]
    assert "mcpServers" not in saved

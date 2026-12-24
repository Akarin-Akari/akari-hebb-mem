"""Unit and integration tests for Task 3: env_loader, daemon_client, server,
embeddings, rerank, session_start hook, and SQLite hot backup.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import os
import sqlite3
import sys
import threading
import urllib.error
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest

# ──────────────────────────────────────────────────────────────────────
# 1. env_loader tests
# ──────────────────────────────────────────────────────────────────────


def test_env_loader_respects_custom_config_and_defaults_to_ahm_home(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from akari_mem.env_loader import get_kb_home, resolve_config

    monkeypatch.delenv("AKARI_MEM_HOME", raising=False)
    monkeypatch.delenv("AKARI_MEM_DATA_DIR", raising=False)
    monkeypatch.delenv("AKARI_MEM_PORT", raising=False)
    monkeypatch.delenv("AKARI_MODEL_CACHE", raising=False)
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.setenv("AHM_HOME", str(tmp_path / "ahm_root"))

    # Defaults derive from AHM_HOME/knowledge
    assert get_kb_home() == tmp_path / "ahm_root" / "knowledge"
    resolved_default = resolve_config({})
    assert resolved_default["data_dir"] == str(tmp_path / "ahm_root" / "knowledge" / "data")
    assert resolved_default["daemon"]["port"] == 37801
    assert resolved_default["daemon"]["host"] == "127.0.0.1"
    assert resolved_default["embedding"]["mode"] == "auto"
    assert resolved_default["embedding"]["model"] == "BAAI/bge-m3"
    assert resolved_default["rerank"]["mode"] == "auto"
    assert resolved_default["rerank"]["model"] == "BAAI/bge-reranker-v2-m3"

    # AKARI_MEM_HOME overrides AHM_HOME/knowledge
    custom_home = tmp_path / "custom_kb_home"
    monkeypatch.setenv("AKARI_MEM_HOME", str(custom_home))
    assert get_kb_home() == custom_home
    resolved_akari_home = resolve_config({})
    assert resolved_akari_home["data_dir"] == str(custom_home / "data")

    # User-specified data_dir, daemon.port, and model settings are NEVER overridden
    user_cfg = {
        "data_dir": str(tmp_path / "my_custom_data"),
        "daemon": {"host": "127.0.0.1", "port": 39123},
        "embedding": {"mode": "onnx", "model": "custom/embed-512", "cache_dir": "/explicit/emb"},
        "rerank": {"mode": "onnx", "model": "custom/rerank", "cache_dir": "/explicit/rnk"},
    }
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf_cache"))
    resolved_custom = resolve_config(user_cfg)
    assert resolved_custom["data_dir"] == str(tmp_path / "my_custom_data")
    assert resolved_custom["daemon"]["port"] == 39123
    assert resolved_custom["embedding"]["mode"] == "onnx"
    assert resolved_custom["embedding"]["model"] == "custom/embed-512"
    assert resolved_custom["embedding"]["cache_dir"] == "/explicit/emb"
    assert resolved_custom["rerank"]["mode"] == "onnx"
    assert resolved_custom["rerank"]["model"] == "custom/rerank"
    assert resolved_custom["rerank"]["cache_dir"] == "/explicit/rnk"
    # Caller's dict is not mutated
    assert "log_level" not in user_cfg

    # resolve_config() with no arguments loads <kb_home>/config.json
    custom_home.mkdir(parents=True, exist_ok=True)
    (custom_home / "config.json").write_text(
        json.dumps({"daemon": {"port": 38888}, "embedding": {"mode": "local", "model": "BAAI/bge-m3"}}),
        encoding="utf-8",
    )
    loaded = resolve_config()
    assert loaded["daemon"]["port"] == 38888
    assert loaded["embedding"]["mode"] == "local"
    assert loaded["embedding"]["cache_dir"] == str(tmp_path / "hf_cache")


def test_env_loader_akari_model_cache_and_data_dir_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from akari_mem.env_loader import load_dotenv, resolve_config

    kb_home = tmp_path / "kb"
    kb_home.mkdir()
    (kb_home / ".env").write_text("AKARI_TEST_DOTENV_KEY=from_dotenv\n", encoding="utf-8")
    monkeypatch.setenv("AKARI_MEM_HOME", str(kb_home))
    monkeypatch.setenv("AKARI_TEST_DOTENV_KEY", "placeholder")
    monkeypatch.delenv("AKARI_TEST_DOTENV_KEY", raising=False)
    monkeypatch.setenv("AKARI_MODEL_CACHE", str(tmp_path / "akari_models"))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf_fallback"))
    monkeypatch.setenv("AKARI_MEM_DATA_DIR", str(tmp_path / "env_data"))

    load_dotenv()
    assert os.environ.get("AKARI_TEST_DOTENV_KEY") == "from_dotenv"

    cfg = resolve_config({})
    assert cfg["data_dir"] == str(tmp_path / "env_data")
    assert cfg["embedding"]["cache_dir"] == str(tmp_path / "akari_models")
    assert cfg["rerank"]["cache_dir"] == str(tmp_path / "akari_models")


def test_env_loader_port_env_overrides_config_and_expands_tilde(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from akari_mem.env_loader import resolve_config

    kb_home = tmp_path / "kb"
    kb_home.mkdir()
    (kb_home / "config.json").write_text(
        json.dumps({"daemon": {"port": 38888}, "data_dir": "~/cfg-data"}),
        encoding="utf-8",
    )
    monkeypatch.setenv("AKARI_MEM_HOME", str(kb_home))
    monkeypatch.setenv("AKARI_MEM_PORT", "39999")
    monkeypatch.delenv("AKARI_MEM_DATA_DIR", raising=False)
    monkeypatch.setenv("AKARI_MODEL_CACHE", "~/akari-cache")

    # AKARI_MEM_PORT overrides config.json daemon.port, and ~/ data_dir expands cleanly
    resolved = resolve_config()
    assert resolved["daemon"]["port"] == 39999
    assert resolved["data_dir"] == os.path.expanduser("~/cfg-data")
    assert os.path.isabs(resolved["data_dir"])
    assert "~" not in resolved["data_dir"]
    assert resolved["embedding"]["cache_dir"] == os.path.expanduser("~/akari-cache")

    # AKARI_MEM_PORT also overrides explicit user_cfg daemon.port, and AKARI_MEM_DATA_DIR expands ~
    monkeypatch.setenv("AKARI_MEM_DATA_DIR", "~/env-data")
    resolved_user = resolve_config({"daemon": {"port": 37777}, "data_dir": "/ignored"})
    assert resolved_user["daemon"]["port"] == 39999
    assert resolved_user["data_dir"] == os.path.expanduser("~/env-data")
    assert os.path.isabs(resolved_user["data_dir"])
    assert "~" not in resolved_user["data_dir"]


def test_env_loader_normalizes_relative_homes_and_data_dirs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from akari_mem.env_loader import get_kb_home, resolve_config

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("AKARI_MEM_HOME", raising=False)
    monkeypatch.delenv("AHM_HOME", raising=False)
    monkeypatch.delenv("AKARI_MEM_DATA_DIR", raising=False)

    # 1) Relative AKARI_MEM_HOME resolves to absolute path and never doubles data_dir
    monkeypatch.setenv("AKARI_MEM_HOME", "relative_kb")
    expected_kb = Path(os.path.abspath("relative_kb"))
    assert get_kb_home() == expected_kb
    assert get_kb_home().is_absolute()
    cfg_rel_kb = resolve_config({})
    assert cfg_rel_kb["data_dir"] == str(expected_kb / "data")

    # 2) Relative config.json data_dir anchors under kb_home
    cfg_rel_user = resolve_config({"data_dir": "custom_sub/data"})
    assert cfg_rel_user["data_dir"] == str(expected_kb / "custom_sub" / "data")

    # 3) Relative AKARI_MEM_DATA_DIR resolves from CWD, NOT under kb_home
    monkeypatch.setenv("AKARI_MEM_DATA_DIR", "cwd_data/store")
    cfg_rel_env = resolve_config({"data_dir": "ignored_sub"})
    assert cfg_rel_env["data_dir"] == os.path.abspath("cwd_data/store")
    assert cfg_rel_env["data_dir"] != str(expected_kb / "cwd_data" / "store")

    # 4) Relative AHM_HOME resolves to absolute <cwd>/<AHM_HOME>/knowledge without doubling
    monkeypatch.delenv("AKARI_MEM_HOME", raising=False)
    monkeypatch.delenv("AKARI_MEM_DATA_DIR", raising=False)
    monkeypatch.setenv("AHM_HOME", "relative_ahm")
    expected_ahm_kb = Path(os.path.abspath("relative_ahm")) / "knowledge"
    assert get_kb_home() == expected_ahm_kb
    assert get_kb_home().is_absolute()
    cfg_rel_ahm = resolve_config({})
    assert cfg_rel_ahm["data_dir"] == str(expected_ahm_kb / "data")


def test_env_loader_init_from_example_writes_to_stderr_not_stdout(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from akari_mem import env_loader

    (tmp_path / ".env.example").write_text("AKARI_MEM_PORT=37801\n", encoding="utf-8")
    monkeypatch.setattr(env_loader, "_PROJECT_ROOT", str(tmp_path))

    copied = env_loader._init_from_example(".env")
    assert copied is True
    assert (tmp_path / ".env").is_file()

    captured = capsys.readouterr()
    assert captured.out == ""
    assert "[akari-mem] Initialized '.env'" in captured.err


# ──────────────────────────────────────────────────────────────────────
# 2. daemon_client + SearchRows tests
# ──────────────────────────────────────────────────────────────────────


def test_search_rows_preserves_list_interface_and_mode() -> None:
    from akari_mem.daemon_client import SearchRows

    rows = SearchRows(
        [{"id": 1, "title": "Alpha", "text": "hello"}],
        mode="fts-fallback",
        degraded="vector-unavailable",
    )
    assert isinstance(rows, list)
    assert len(rows) == 1
    assert rows[0]["title"] == "Alpha"
    assert rows == [{"id": 1, "title": "Alpha", "text": "hello"}]
    assert rows.mode == "fts-fallback"
    assert rows.degraded == "vector-unavailable"
    assert json.loads(json.dumps(rows)) == [{"id": 1, "title": "Alpha", "text": "hello"}]

    # Empty SearchRows still preserves mode & degraded metadata
    empty_rows = SearchRows([], mode="fts-fallback", degraded="vector-unavailable")
    assert isinstance(empty_rows, list)
    assert not empty_rows
    assert empty_rows.mode == "fts-fallback"
    assert empty_rows.degraded == "vector-unavailable"


def test_daemon_client_default_port_and_header_propagation(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from akari_mem.daemon_client import DEFAULT_PORT, DaemonClient, SearchRows

    assert DEFAULT_PORT == 37801
    monkeypatch.setenv("AKARI_MEM_HOME", str(tmp_path / "empty_kb"))
    monkeypatch.delenv("AKARI_MEM_PORT", raising=False)
    default_client = DaemonClient()
    assert default_client.port == 37801

    captured_paths: list[str] = []

    class _MockHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            captured_paths.append(self.path)
            body = json.dumps([{"id": 7, "title": "Fallback Hit", "text": "body"}]).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("X-AHM-Search-Mode", "fts-fallback")
            self.send_header("X-AHM-Degraded", "vector-unavailable")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = HTTPServer(("127.0.0.1", 0), _MockHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        client = DaemonClient(host="127.0.0.1", port=port, auto_spawn=False)
        rows = client.deep_search("query", limit=3, exclude_projects=["secret-proj", "tmp"])
        assert isinstance(rows, SearchRows)
        assert rows.mode == "fts-fallback"
        assert rows.degraded == "vector-unavailable"
        assert len(rows) == 1
        assert rows[0]["id"] == 7
        assert len(captured_paths) == 1
        assert "exclude_projects=" in captured_paths[0]
        assert "secret-proj" in captured_paths[0]
    finally:
        server.shutdown()
        server.server_close()


def test_daemon_client_get_only_retry_and_auto_spawn_false(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from akari_mem.daemon_client import DaemonClient, DaemonError

    # 1) POST/PUT/DELETE MUST NEVER retry on connection failure even with auto_spawn=True
    post_calls = 0
    spawn_calls = 0

    def fake_urlopen_fail(req: Any, timeout: float = 1.0) -> Any:
        nonlocal post_calls
        post_calls += 1
        raise urllib.error.URLError(ConnectionRefusedError("offline"))

    def spy_ensure_never(auto_spawn: bool = True) -> bool:
        nonlocal spawn_calls
        spawn_calls += 1
        return True

    client = DaemonClient(host="127.0.0.1", port=37899, auto_spawn=True)
    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen_fail)
    monkeypatch.setattr(client, "ensure_running", spy_ensure_never)

    with pytest.raises(DaemonError):
        client.save_memory("Title", "Text")
    assert post_calls == 1
    assert spawn_calls == 0

    post_calls = 0
    with pytest.raises(DaemonError):
        client.update_memory(1, title="New")
    assert post_calls == 1

    post_calls = 0
    with pytest.raises(DaemonError):
        client.delete_memory(1)
    assert post_calls == 1

    # 2) GET DOES retry once when auto_spawn=True and ensure_running succeeds
    get_attempts = 0
    ensure_called = 0

    class _FakeResp:
        headers: dict[str, str] = {}

        def read(self) -> bytes:
            return b'[{"id": 1, "title": "OK"}]'

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

    def fake_urlopen_recover(req: Any, timeout: float = 1.0) -> Any:
        nonlocal get_attempts
        get_attempts += 1
        if get_attempts == 1:
            raise urllib.error.URLError(ConnectionRefusedError("offline"))
        return _FakeResp()

    def fake_ensure(auto_spawn: bool = True) -> bool:
        nonlocal ensure_called
        ensure_called += 1
        return True

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen_recover)
    monkeypatch.setattr(client, "ensure_running", fake_ensure)
    result = client.quick_search("hello")
    assert get_attempts == 2
    assert ensure_called == 1
    assert result == [{"id": 1, "title": "OK"}]

    # 3) auto_spawn=False MUST NOT spawn daemon on GET failure or ensure_running()
    no_spawn_client = DaemonClient(host="127.0.0.1", port=37899, auto_spawn=False)
    spawned = False

    def spy_spawn() -> None:
        nonlocal spawned
        spawned = True

    monkeypatch.setattr(no_spawn_client, "_spawn", spy_spawn)
    monkeypatch.setattr(no_spawn_client, "is_running", lambda timeout=2.0: False)
    assert no_spawn_client.ensure_running() is False
    assert spawned is False

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen_fail)
    with pytest.raises(DaemonError):
        no_spawn_client.quick_search("hello")
    assert spawned is False


def test_daemon_client_spawn_uses_module_invocation(monkeypatch: pytest.MonkeyPatch) -> None:
    from akari_mem.daemon_client import DaemonClient

    captured_cmd: list[str] = []
    captured_kwargs: dict[str, Any] = {}

    def fake_popen(cmd: list[str], **kwargs: Any) -> Any:
        captured_cmd.extend(cmd)
        captured_kwargs.update(kwargs)
        return object()

    monkeypatch.setattr("subprocess.Popen", fake_popen)
    client = DaemonClient(host="127.0.0.1", port=37811)
    client._spawn()

    assert captured_cmd[1:] == ["-m", "akari_mem.api_server", "--daemon", "--port", "37811"]
    assert captured_kwargs["stdin"] is not None
    assert client._spawned is True


# ──────────────────────────────────────────────────────────────────────
# 3. SQLite hot backup tests
# ──────────────────────────────────────────────────────────────────────


def _seed_sqlite_db(db_path: Path) -> None:
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute(
            """
            CREATE TABLE memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                text TEXT NOT NULL,
                tags TEXT DEFAULT '',
                project TEXT DEFAULT '',
                source TEXT DEFAULT 'manual',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            "INSERT INTO memories (title, text, tags, project, source, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                "Hot Backup Note",
                "Verify WAL snapshot integrity",
                "backup,test",
                "proj-a",
                "test",
                "2026-01-01",
                "2026-01-01",
            ),
        )
        conn.commit()
    finally:
        conn.close()


def test_sqlite_hot_backup_creates_verified_snapshot(tmp_path: Path) -> None:
    from akari_mem.backup import create_backup, verify_backup

    db_path = tmp_path / "source" / "akari-mem.db"
    db_path.parent.mkdir(parents=True)
    _seed_sqlite_db(db_path)

    backup_dir = tmp_path / "backups"
    manifest = create_backup(db_path, backup_dir)

    snapshot_path = Path(manifest["snapshot_path"])
    manifest_path = Path(manifest["manifest_path"])
    assert snapshot_path.is_file()
    assert manifest_path.is_file()
    assert snapshot_path.parent == backup_dir
    assert manifest["integrity_check"] == "ok"
    assert manifest["memory_count"] == 1
    assert len(manifest["sha256"]) == 64

    # Verify passes on untouched backup
    assert verify_backup(manifest_path) is True

    # Snapshot actually contains the committed row
    conn = sqlite3.connect(f"{snapshot_path.as_uri()}?mode=ro", uri=True)
    try:
        rows = conn.execute("SELECT title, text FROM memories").fetchall()
        assert rows == [("Hot Backup Note", "Verify WAL snapshot integrity")]
    finally:
        conn.close()


def test_sqlite_hot_backup_detects_tamper_and_missing_files(tmp_path: Path) -> None:
    from akari_mem.backup import create_backup, verify_backup

    db_path = tmp_path / "akari-mem.db"
    _seed_sqlite_db(db_path)
    backup_dir = tmp_path / "backups"
    manifest = create_backup(db_path, backup_dir)

    snapshot_path = Path(manifest["snapshot_path"])
    manifest_path = Path(manifest["manifest_path"])
    assert verify_backup(manifest_path) is True

    # 1) Tamper with snapshot bytes -> verify_backup MUST return False
    original_bytes = snapshot_path.read_bytes()
    tampered = bytearray(original_bytes)
    tampered[-1] ^= 0xFF
    snapshot_path.write_bytes(bytes(tampered))
    assert verify_backup(manifest_path) is False

    # Restore snapshot and verify returns True again
    snapshot_path.write_bytes(original_bytes)
    assert verify_backup(manifest_path) is True

    # 2) Tamper with manifest checksum -> False
    manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_data["sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest_data), encoding="utf-8")
    assert verify_backup(manifest_path) is False

    # 3) Missing manifest -> False
    assert verify_backup(tmp_path / "nonexistent.json") is False

    # 4) Missing snapshot -> False
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    snapshot_path.unlink()
    assert verify_backup(manifest_path) is False


def test_create_snapshot_unlinks_orphaned_target_when_manifest_publish_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from akari_mem import backup

    db_path = tmp_path / "source.db"
    _seed_sqlite_db(db_path)

    # Case 1: Manifest link races with existing file -> target MUST be unlinked
    dest_race = tmp_path / "out_race" / "snap.db"
    dest_race.parent.mkdir()
    real_link = os.link
    link_calls = 0

    def fail_on_manifest_link(src: Any, dst: Any) -> None:
        nonlocal link_calls
        link_calls += 1
        if link_calls == 2:
            raise FileExistsError("manifest race")
        real_link(src, dst)

    monkeypatch.setattr(os, "link", fail_on_manifest_link)
    with pytest.raises(backup.SnapshotError) as exc_info:
        backup.create_snapshot(db_path, dest_race)
    assert exc_info.value.code == "DESTINATION_EXISTS"
    assert not dest_race.exists()
    assert not Path(str(dest_race) + ".json").exists()
    assert list(dest_race.parent.iterdir()) == []

    # Case 2: Post-target-link check fails (e.g., deadline or sidecar) -> target MUST be unlinked
    monkeypatch.setattr(os, "link", real_link)
    dest_sidecar = tmp_path / "out_sidecar" / "snap.db"
    dest_sidecar.parent.mkdir()
    real_check_sidecars = backup._check_destination_sidecars
    sidecar_calls = 0

    def fail_after_target_link(path: Path) -> None:
        nonlocal sidecar_calls
        sidecar_calls += 1
        if sidecar_calls == 3:
            raise backup.SnapshotError("DESTINATION_EXISTS", "sidecar appeared")
        real_check_sidecars(path)

    monkeypatch.setattr(backup, "_check_destination_sidecars", fail_after_target_link)
    with pytest.raises(backup.SnapshotError) as exc_info2:
        backup.create_snapshot(db_path, dest_sidecar)
    assert exc_info2.value.code == "DESTINATION_EXISTS"
    assert not dest_sidecar.exists()
    assert not Path(str(dest_sidecar) + ".json").exists()
    assert list(dest_sidecar.parent.iterdir()) == []

    # Case 3: Pre-existing target (race on first os.link) MUST NOT be deleted
    monkeypatch.setattr(backup, "_check_destination_sidecars", real_check_sidecars)
    dest_pre = tmp_path / "out_pre" / "snap.db"
    dest_pre.parent.mkdir()

    def race_before_target_link(src: Any, dst: Any) -> None:
        Path(dst).write_bytes(b"pre-existing-content")
        raise FileExistsError("target appeared")

    monkeypatch.setattr(os, "link", race_before_target_link)
    with pytest.raises(backup.SnapshotError) as exc_info3:
        backup.create_snapshot(db_path, dest_pre)
    assert exc_info3.value.code == "DESTINATION_EXISTS"
    assert dest_pre.read_bytes() == b"pre-existing-content"


# ──────────────────────────────────────────────────────────────────────
# 4. server.py tests (8 tools, FastMCP, degraded banner, offline guard, fd 2)
# ──────────────────────────────────────────────────────────────────────


def test_server_preserves_fastmcp_8_tools_and_degraded_banner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mcp.server.fastmcp import FastMCP

    from akari_mem import server
    from akari_mem.daemon_client import SearchRows

    # Importing server must NOT have redirected OS fd 2
    assert server._stderr_redirected is False

    # FastMCP("akari-mem") preserved, NOT DomainServer
    assert isinstance(server.mcp, FastMCP)
    assert server.mcp.name == "akari-mem"

    # All 8 original tool names exist with expected signatures
    expected_tools = {
        "quick_search": ["query", "limit", "project", "tags"],
        "search_memory": ["query", "limit", "project", "tags"],
        "get_memory": ["memory_id"],
        "save_memory": ["title", "text", "tags", "project"],
        "list_memories": ["limit"],
        "delete_memory": ["memory_id"],
        "update_memory": ["memory_id", "title", "text", "tags", "project"],
        "get_stats": [],
    }
    registered_tools = asyncio.run(server.mcp.list_tools())
    registered_names = {t.name for t in registered_tools}
    assert set(expected_tools.keys()) == registered_names

    for tool_name, expected_params in expected_tools.items():
        fn = getattr(server, tool_name)
        assert list(inspect.signature(fn).parameters.keys()) == expected_params

    # Degraded banner shown when mode == "fts-fallback" (non-empty and empty)
    class _FakeClient:
        def __init__(self, rows: SearchRows) -> None:
            self._rows = rows

        def deep_search(self, *args: Any, **kwargs: Any) -> SearchRows:
            return self._rows

    degraded_rows = SearchRows(
        [{"id": 42, "title": "Degraded Hit", "text": "fts fallback body", "rrf_score": "-"}],
        mode="fts-fallback",
        degraded="vector-unavailable",
    )
    monkeypatch.setattr(server, "_client", _FakeClient(degraded_rows))
    out = asyncio.run(server.search_memory("test query"))
    assert "[deep: FTS only, vector unavailable]" in out
    assert "Degraded Hit" in out

    empty_degraded = SearchRows([], mode="fts-fallback", degraded="vector-unavailable")
    monkeypatch.setattr(server, "_client", _FakeClient(empty_degraded))
    out_empty = asyncio.run(server.search_memory("test query"))
    assert "[deep: FTS only, vector unavailable]" in out_empty


def test_server_offline_maintenance_guard_refuses_when_daemon_running(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from akari_mem import server

    class _RunningClient:
        base_url = "http://127.0.0.1:37801"

        def is_running(self) -> bool:
            return True

    monkeypatch.setattr(server, "_client", _RunningClient())

    for flag in ("--rebuild", "--migrate", "--rebuild-fts", "rebuild-fts"):
        with pytest.raises(SystemExit):
            server.main([flag])


def test_server_mutating_tools_ensure_daemon_preflight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from akari_mem import server

    events: list[str] = []

    class _SpyClient:
        base_url = "http://127.0.0.1:37801"

        def __init__(self, alive: bool) -> None:
            self._alive = alive

        def ensure_running(self, auto_spawn: bool | None = None) -> bool:
            events.append("ensure")
            return self._alive

        def save_memory(self, **kwargs: Any) -> dict[str, Any]:
            events.append("save")
            return {"id": 11, "pending_index": 0, "warmup": "ready"}

        def update_memory(self, memory_id: int, **kwargs: Any) -> dict[str, Any]:
            events.append("update")
            return {"changed_fields": sorted(kwargs.keys()), "reindex_queued": True}

        def delete_memory(self, memory_id: int) -> dict[str, Any]:
            events.append("delete")
            return {"deleted": True}

    # 1) When daemon spawns/is running: ensure runs pre-flight before each mutating call
    monkeypatch.setattr(server, "_client", _SpyClient(alive=True))

    save_out = asyncio.run(server.save_memory("Title", "Body"))
    assert "#11" in save_out
    assert events == ["ensure", "save"]

    events.clear()
    upd_out = asyncio.run(server.update_memory(11, title="New"))
    assert "Memory #11 updated." in upd_out
    assert events == ["ensure", "update"]

    events.clear()
    del_out = asyncio.run(server.delete_memory(11))
    assert "Memory #11 deleted." in del_out
    assert events == ["ensure", "delete"]

    # No-op update with no fields returns early without calling ensure_running
    events.clear()
    noop_out = asyncio.run(server.update_memory(11))
    assert "No fields to update" in noop_out
    assert events == []

    # 2) When ensure_running fails: mutating tools return daemon error without sending mutation
    monkeypatch.setattr(server, "_client", _SpyClient(alive=False))
    for coro in (
        server.save_memory("Title", "Body"),
        server.update_memory(11, title="New"),
        server.delete_memory(11),
    ):
        events.clear()
        out = asyncio.run(coro)
        assert "[daemon error]" in out
        assert events == ["ensure"]


# ──────────────────────────────────────────────────────────────────────
# 5. embeddings.py & rerank.py tests
# ──────────────────────────────────────────────────────────────────────


def test_embeddings_onnx_non_1024d_dimension_and_no_personal_paths(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from akari_mem import embeddings

    # Source file must not contain hardcoded personal user paths
    src = Path(embeddings.__file__).read_text(encoding="utf-8")
    assert "/Users/akari" not in src
    assert "C:\\Users\\" not in src

    # Test OnnxEmbeddingProvider fallback outputs[0] dimension extraction for non-1024d (e.g. 512d)
    model_dir = tmp_path / "bge-small-onnx"
    onnx_dir = model_dir / "onnx"
    onnx_dir.mkdir(parents=True)
    (onnx_dir / "model.onnx").write_bytes(b"fake")
    (onnx_dir / "tokenizer.json").write_text("{}", encoding="utf-8")

    class _FakeOutput:
        def __init__(self, name: str, shape: list[Any]) -> None:
            self.name = name
            self.shape = shape

    class _FakeInput:
        def __init__(self, name: str) -> None:
            self.name = name

    class _FakeSession:
        def get_inputs(self) -> list[_FakeInput]:
            return [_FakeInput("input_ids"), _FakeInput("attention_mask")]

        def get_outputs(self) -> list[_FakeOutput]:
            return [_FakeOutput("last_hidden_state", ["batch", "seq", 512])]

        def get_providers(self) -> list[str]:
            return ["CPUExecutionProvider"]

    class _FakeOrt:
        class GraphOptimizationLevel:
            ORT_ENABLE_EXTENDED = 2

        class ExecutionMode:
            ORT_SEQUENTIAL = 0

        class SessionOptions:
            graph_optimization_level = 0
            enable_mem_pattern = True
            enable_cpu_mem_arena = True
            log_severity_level = 0
            intra_op_num_threads = 0
            inter_op_num_threads = 0
            execution_mode = 0

        @staticmethod
        def set_default_logger_severity(_level: int) -> None:
            pass

        @staticmethod
        def get_available_providers() -> list[str]:
            return ["CPUExecutionProvider"]

        @staticmethod
        def InferenceSession(*args: Any, **kwargs: Any) -> _FakeSession:  # noqa: N802
            return _FakeSession()

    class _FakeTokenizer:
        @staticmethod
        def from_file(_path: str) -> _FakeTokenizer:
            return _FakeTokenizer()

        def enable_padding(self, **kwargs: Any) -> None:
            pass

        def enable_truncation(self, **kwargs: Any) -> None:
            pass

    monkeypatch.setitem(sys.modules, "onnxruntime", _FakeOrt)
    fake_tok_mod = type(sys)("tokenizers")
    fake_tok_mod.Tokenizer = _FakeTokenizer  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "tokenizers", fake_tok_mod)

    provider = embeddings.OnnxEmbeddingProvider(
        model_path=str(model_dir),
        model_name="Xenova/bge-small-zh-v1.5",
    )
    assert provider.dimension == 512

    # Fallback outputs[0] with symbolic, dynamic (None), empty, or non-positive last dim must not crash
    for dynamic_shape in (
        ["batch", "seq", "hidden_size"],
        ["batch", None],
        [],
        ["batch", -1],
    ):

        class _DynamicSession(_FakeSession):
            def get_outputs(self, _shape: list[Any] = dynamic_shape) -> list[_FakeOutput]:
                return [_FakeOutput("last_hidden_state", _shape)]

        monkeypatch.setattr(_FakeOrt, "InferenceSession", staticmethod(lambda *a, _s=_DynamicSession, **kw: _s()))
        dyn_provider = embeddings.OnnxEmbeddingProvider(
            model_path=str(model_dir),
            model_name="custom/dynamic-onnx",
        )
        assert dyn_provider.dimension == 1024


def test_rerank_onnx_fallback_cache_dir_consistency_and_no_personal_paths(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from akari_mem import rerank

    src = Path(rerank.__file__).read_text(encoding="utf-8")
    assert "/Users/akari" not in src
    assert "C:\\Users\\" not in src

    cache_root = str(tmp_path / "model_cache")
    monkeypatch.setenv("AKARI_MODEL_CACHE", cache_root)
    monkeypatch.setattr(rerank, "_has_torch_st", lambda: False)

    # Both auto-fallback and direct OnnxReranker(cache_dir=None) resolve to the EXACT same cache_dir
    auto_fallback = rerank.create_reranker({"mode": "auto"})
    direct_onnx = rerank.OnnxReranker()
    explicit_mode_onnx = rerank.create_reranker({"mode": "onnx"})

    assert isinstance(auto_fallback, rerank.OnnxReranker)
    assert isinstance(explicit_mode_onnx, rerank.OnnxReranker)
    assert auto_fallback._cache_dir == direct_onnx._cache_dir == explicit_mode_onnx._cache_dir == cache_root

    # Explicit cache_dir is preserved intact
    custom_cache = str(tmp_path / "custom_fastembed")
    explicit_auto = rerank.create_reranker({"mode": "auto", "cache_dir": custom_cache})
    assert isinstance(explicit_auto, rerank.OnnxReranker)
    assert explicit_auto._cache_dir == custom_cache


# ──────────────────────────────────────────────────────────────────────
# 6. hooks/session_start.py tests
# ──────────────────────────────────────────────────────────────────────


def test_session_start_hook_reads_sqlite_readonly_without_daemon(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from akari_mem.hooks import session_start

    kb_home = tmp_path / "kb"
    data_dir = kb_home / "data"
    data_dir.mkdir(parents=True)
    db_path = data_dir / "akari-mem.db"
    _seed_sqlite_db(db_path)

    monkeypatch.setenv("AKARI_MEM_HOME", str(kb_home))
    monkeypatch.delenv("AKARI_MEM_DATA_DIR", raising=False)

    # Verify sqlite3.connect is called with mode=ro and uri=True
    connect_calls: list[tuple[Any, dict[str, Any]]] = []
    real_connect = sqlite3.connect

    def spy_connect(database: Any, *args: Any, **kwargs: Any) -> sqlite3.Connection:
        connect_calls.append((database, kwargs))
        return real_connect(database, *args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", spy_connect)

    rc = session_start.main()
    assert rc == 0
    captured = capsys.readouterr()
    assert "Hot Backup Note" in captured.err
    assert len(connect_calls) == 1
    db_uri, connect_kwargs = connect_calls[0]
    assert isinstance(db_uri, str) and "mode=ro" in db_uri
    assert connect_kwargs.get("uri") is True

    # Missing DB exits cleanly with no error output
    monkeypatch.setenv("AKARI_MEM_HOME", str(tmp_path / "missing_kb"))
    rc_missing = session_start.main()
    assert rc_missing == 0
    assert capsys.readouterr().err == ""


def test_user_prompt_hook_and_api_server_share_kb_home_config_and_readonly_db(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from akari_mem import api_server, server
    from akari_mem.hooks import user_prompt
    from akari_mem.store import MemoryStore

    kb_home = tmp_path / "unified_kb"
    data_dir = kb_home / "data"
    data_dir.mkdir(parents=True)
    (kb_home / "config.json").write_text(
        json.dumps({"daemon": {"port": 38444}}),
        encoding="utf-8",
    )

    # Seed SQLite with FTS5 table using MemoryStore.init_sqlite
    db_path = data_dir / "akari-mem.db"
    MemoryStore.init_sqlite(str(db_path))
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            "INSERT INTO memories (title, text, tags, project, source, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                "Unified Config Note",
                "Deployment playbook for kubernetes",
                "k8s",
                "infra",
                "test",
                "2026-01-01",
                "2026-01-01",
            ),
        )
        conn.execute(
            "INSERT INTO memories_fts (rowid, title, text, tags) VALUES (1, ?, ?, ?)",
            ("Unified Config Note", "Deployment playbook for kubernetes", "k8s"),
        )
        conn.commit()
    finally:
        conn.close()

    monkeypatch.setenv("AKARI_MEM_HOME", str(kb_home))
    monkeypatch.delenv("AKARI_MEM_DATA_DIR", raising=False)
    monkeypatch.delenv("AKARI_MEM_PORT", raising=False)

    # api_server.load_config() and server.load_config() MUST resolve identically
    api_cfg = api_server.load_config()
    srv_cfg = server.load_config()
    assert api_cfg["data_dir"] == srv_cfg["data_dir"] == str(data_dir)
    assert api_cfg["daemon"]["port"] == srv_cfg["daemon"]["port"] == 38444

    # user_prompt hook opens <kb_home>/data/akari-mem.db in strict read-only mode (mode=ro, uri=True)
    connect_calls: list[tuple[Any, dict[str, Any]]] = []
    real_connect = sqlite3.connect

    def spy_connect(database: Any, *args: Any, **kwargs: Any) -> sqlite3.Connection:
        connect_calls.append((database, kwargs))
        return real_connect(database, *args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", spy_connect)

    rc = user_prompt.main(json.dumps({"user_prompt": "kubernetes deployment playbook"}))
    assert rc == 0
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "Unified Config Note" in captured.err
    assert len(connect_calls) == 1
    db_uri, connect_kwargs = connect_calls[0]
    assert isinstance(db_uri, str) and "mode=ro" in db_uri
    assert str(data_dir.resolve().as_uri()) in db_uri
    assert connect_kwargs.get("uri") is True


def test_ensure_hf_hub_compat_restores_missing_httpx(monkeypatch: pytest.MonkeyPatch) -> None:
    import types

    import httpx

    from akari_mem.embeddings import ensure_hf_hub_compat

    fake_hf_pkg = types.ModuleType("huggingface_hub")
    fake_hf_utils = types.ModuleType("huggingface_hub.utils")
    fake_hf_pkg.utils = fake_hf_utils  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf_pkg)
    monkeypatch.setitem(sys.modules, "huggingface_hub.utils", fake_hf_utils)
    assert not hasattr(fake_hf_utils, "httpx")
    ensure_hf_hub_compat()
    assert getattr(fake_hf_utils, "httpx", None) is httpx

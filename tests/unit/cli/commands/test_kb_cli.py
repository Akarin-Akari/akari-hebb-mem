"""Unit tests for Task 9: ahm kb sidecar management, AHM_HOME defaults, and service coordination."""

from __future__ import annotations

import json
import signal
import sqlite3
import stat
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner

from hebb.cli._url import resolve_server_url
from hebb.cli.commands import doctor as doctor_cli
from hebb.cli.commands import service as service_cli
from hebb.cli.commands import status as status_cli
from hebb.cli.main import main
from hebb.config.init import default_init_target
from hebb.config.loader import find_config_file
from hebb.config.settings import Settings
from hebb.config.workspace import get_default_home, resolve_workspace
from hebb.upgrade import installer
from hebb.utils import service as service_util
from hebb.utils import service_manager as sm


def _create_minimal_akari_db(db_path: Path) -> None:
    """Create a valid minimal akari-mem SQLite DB for backup tests."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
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
            """
            INSERT INTO memories (title, text, tags, project, source, created_at, updated_at)
            VALUES ('t1', 'hello world', 'test', 'proj', 'unit', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')
            """
        )
        conn.commit()
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# 1. Default port, AHM_HOME / HEBB_HOME precedence, and OS service labels
# ---------------------------------------------------------------------------


def test_default_port_is_18321_and_overridable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HEBB_URL", raising=False)
    monkeypatch.delenv("HEBB_HOME", raising=False)
    monkeypatch.delenv("AHM_HOME", raising=False)

    assert Settings().port == 18321
    assert Settings(port=8321).port == 8321
    assert Settings().manage_kb_with_service is False

    # Config file overrides default port
    cfg_dir = tmp_path / "cfg"
    cfg_dir.mkdir()
    (cfg_dir / "hebb.json").write_text(json.dumps({"port": 19999}), encoding="utf-8")
    monkeypatch.setenv("HEBB_HOME", str(cfg_dir))
    monkeypatch.chdir(tmp_path)
    assert resolve_server_url() == "http://127.0.0.1:19999"
    assert service_util.resolve_base_url() == "http://127.0.0.1:19999"

    # HEBB_URL overrides config file
    monkeypatch.setenv("HEBB_URL", "http://127.0.0.1:28321/")
    assert resolve_server_url() == "http://127.0.0.1:28321"
    assert service_util.resolve_base_url() == "http://127.0.0.1:28321"

    # Fallback when load_settings raises uses 18321
    monkeypatch.delenv("HEBB_URL", raising=False)
    monkeypatch.setattr(
        "hebb.config.loader.load_settings",
        lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    assert service_util.resolve_base_url() == "http://localhost:18321"


def test_ahm_home_vs_hebb_home_precedence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_home = tmp_path / "user_home"
    fake_home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: fake_home)
    monkeypatch.delenv("HEBB_HOME", raising=False)
    monkeypatch.delenv("AHM_HOME", raising=False)
    empty_cwd = tmp_path / "empty_cwd"
    empty_cwd.mkdir()
    monkeypatch.chdir(empty_cwd)

    # 4. Default fallback: ~/.akari-hebb-mem/memory
    expected_default = fake_home / ".akari-hebb-mem" / "memory"
    assert get_default_home() == expected_default
    assert default_init_target() == expected_default.resolve()
    assert sm.resolve_service_home(None) == expected_default.resolve()

    # 3. AHM_HOME -> <AHM_HOME>/memory
    ahm_root = tmp_path / "ahm_root"
    monkeypatch.setenv("AHM_HOME", str(ahm_root))
    expected_ahm = (ahm_root / "memory").resolve()
    assert get_default_home() == expected_ahm
    assert default_init_target() == expected_ahm
    assert sm.resolve_service_home(None) == expected_ahm
    assert resolve_workspace() == expected_ahm

    # find_config_file checks <AHM_HOME>/memory/hebb.json and does NOT fall back to ~/.akari-hebb-mem/memory
    expected_default.mkdir(parents=True, exist_ok=True)
    (expected_default / "hebb.json").write_text("{}", encoding="utf-8")
    assert find_config_file(empty_cwd) is None
    (expected_ahm / "hebb.json").write_text("{}", encoding="utf-8")
    assert find_config_file(empty_cwd) == expected_ahm / "hebb.json"

    # 2. HEBB_HOME overrides AHM_HOME
    hebb_root = tmp_path / "explicit_hebb"
    monkeypatch.setenv("HEBB_HOME", str(hebb_root))
    assert default_init_target() == hebb_root.resolve()
    assert sm.resolve_service_home(None) == hebb_root.resolve()
    assert resolve_workspace() == hebb_root.resolve()

    # 1. Explicit arg overrides HEBB_HOME and AHM_HOME
    explicit_arg = tmp_path / "cli_explicit"
    assert sm.resolve_service_home(explicit_arg) == explicit_arg.resolve()


def test_os_service_identifiers_never_collide_with_production(tmp_path: Path) -> None:
    assert sm.SERVICE_LABEL == "com.akari-hebb-mem.server"
    assert sm.SERVICE_LABEL != "com.hebb.server"
    assert sm.SERVICE_NAME == "akari-hebb-mem"
    assert sm.WINDOWS_TASK_NAME == "AkariHebbMem"

    launchd = sm.LaunchdManager(scope="user", home=tmp_path)
    assert launchd.install_path.name == "com.akari-hebb-mem.server.plist"
    plist = launchd._plist()
    assert "com.akari-hebb-mem.server" in plist
    assert "com.hebb.server" not in plist

    systemd = sm.SystemdManager(scope="user", home=tmp_path)
    assert systemd.install_path.name == "akari-hebb-mem.service"


def test_editable_install_detects_akari_hebb_mem_package(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pkg = tmp_path / "repo" / "src" / "hebb"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "repo" / "pyproject.toml").write_text('[project]\nname = "akari-hebb-mem"\n', encoding="utf-8")
    monkeypatch.setattr(installer.hebb, "__file__", str(pkg / "__init__.py"))
    monkeypatch.setattr(installer.Distribution, "from_name", staticmethod(lambda _n: (_ for _ in ()).throw(RuntimeError())))
    assert installer._is_editable_install() is True


# ---------------------------------------------------------------------------
# 2. kb CLI command group & subcommands
# ---------------------------------------------------------------------------


def test_kb_command_group_registered_in_main_cli() -> None:
    assert "kb" in main.commands
    kb_group = main.commands["kb"]
    expected_subcommands = {"start", "stop", "status", "logs", "backup", "migrate", "rebuild", "rebuild-fts"}
    assert expected_subcommands.issubset(set(kb_group.commands.keys()))  # type: ignore[attr-defined]


def test_kb_status_is_read_only_and_never_spawns(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from hebb.cli.commands import kb as kb_cli

    monkeypatch.setenv("AHM_HOME", str(tmp_path))
    created_clients: list[dict[str, Any]] = []

    class _FakeClient:
        def __init__(self, host: str = "127.0.0.1", port: int = 37801, auto_spawn: bool = True, **_k: Any) -> None:
            self.host = host
            self.port = port
            self.base_url = f"http://{host}:{port}"
            self.auto_spawn = auto_spawn
            created_clients.append({"host": host, "port": port, "auto_spawn": auto_spawn})

        def is_running(self, timeout: float = 2.0) -> bool:
            return False

        def ensure_running(self, **_k: Any) -> bool:
            raise AssertionError("kb status must NEVER spawn the daemon")

        def _spawn(self) -> None:
            raise AssertionError("kb status must NEVER spawn the daemon")

    monkeypatch.setattr("akari_mem.daemon_client.DaemonClient", _FakeClient)
    runner = CliRunner()
    result = runner.invoke(kb_cli.kb_cmd, ["status"])
    assert result.exit_code == 0, result.output
    assert created_clients and created_clients[0]["auto_spawn"] is False
    assert "stopped" in result.output.lower()
    assert "37801" in result.output


def test_kb_status_running_shows_models_counts_and_device(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from hebb.cli.commands import kb as kb_cli

    monkeypatch.setenv("AHM_HOME", str(tmp_path))

    class _RunningClient:
        def __init__(self, host: str = "127.0.0.1", port: int = 37801, auto_spawn: bool = True, **_k: Any) -> None:
            assert auto_spawn is False
            self.base_url = f"http://{host}:{port}"

        def is_running(self, timeout: float = 2.0) -> bool:
            return True

        def get_stats(self) -> dict[str, Any]:
            return {
                "total": 42,
                "index_queue_size": 3,
                "embedding": "BAAI/bge-m3 [LocalEmbeddingProvider]",
                "rerank": "BAAI/bge-reranker-v2-m3 [LocalReranker]",
                "models_loaded": True,
                "embedding_loaded": True,
                "reranker_loaded": True,
                "warmup": "ready",
                "device": "mps",
            }

    monkeypatch.setattr("akari_mem.daemon_client.DaemonClient", _RunningClient)
    runner = CliRunner()
    result = runner.invoke(kb_cli.kb_cmd, ["status"])
    assert result.exit_code == 0, result.output
    assert "running" in result.output.lower()
    assert "BAAI/bge-m3" in result.output
    assert "BAAI/bge-reranker-v2-m3" in result.output
    assert "42" in result.output
    assert "3" in result.output
    assert "mps" in result.output.lower()


def test_kb_start_and_stop_subcommands(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from hebb.cli.commands import kb as kb_cli

    monkeypatch.setenv("AHM_HOME", str(tmp_path))
    events: list[str] = []

    class _StartClient:
        host = "127.0.0.1"
        port = 37801
        base_url = "http://127.0.0.1:37801"

        def ensure_running(self, auto_spawn: bool | None = None) -> bool:
            events.append(f"ensure_running:{auto_spawn}")
            return True

        def get_stats(self) -> dict[str, Any]:
            return {
                "total": 7,
                "index_queue_size": 0,
                "embedding": "BAAI/bge-m3",
                "rerank": "BAAI/bge-reranker-v2-m3",
                "warmup": "ready",
                "device": "cpu",
            }

    monkeypatch.setattr("akari_mem.daemon_client.get_client", lambda *a, **k: _StartClient())
    runner = CliRunner()
    start_res = runner.invoke(kb_cli.kb_cmd, ["start"])
    assert start_res.exit_code == 0, start_res.output
    assert events == ["ensure_running:True"]
    assert "37801" in start_res.output
    assert "BAAI/bge-m3" in start_res.output

    # Stop when not running exits 0 cleanly
    class _StoppedClient:
        def __init__(self, host: str = "127.0.0.1", port: int = 37801, auto_spawn: bool = True, **_k: Any) -> None:
            assert auto_spawn is False
            self.base_url = f"http://{host}:{port}"

        def is_running(self, timeout: float = 2.0) -> bool:
            return False

        def shutdown(self) -> dict[str, Any]:
            raise AssertionError("shutdown should not be called when already stopped")

    monkeypatch.setattr("akari_mem.daemon_client.DaemonClient", _StoppedClient)
    stop_res = runner.invoke(kb_cli.kb_cmd, ["stop"])
    assert stop_res.exit_code == 0, stop_res.output
    assert "not running" in stop_res.output.lower()

    # Stop when running invokes shutdown()
    shutdown_called = {"value": False}

    class _RunningStopClient:
        def __init__(self, host: str = "127.0.0.1", port: int = 37801, auto_spawn: bool = True, **_k: Any) -> None:
            assert auto_spawn is False
            self.base_url = f"http://{host}:{port}"
            self._running = True

        def is_running(self, timeout: float = 2.0) -> bool:
            return self._running

        def shutdown(self) -> dict[str, Any]:
            shutdown_called["value"] = True
            self._running = False
            return {"status": "shutting_down"}

    monkeypatch.setattr("akari_mem.daemon_client.DaemonClient", _RunningStopClient)
    stop_res2 = runner.invoke(kb_cli.kb_cmd, ["stop"])
    assert stop_res2.exit_code == 0, stop_res2.output
    assert shutdown_called["value"] is True


def test_kb_logs_subcommand_default_and_warmup(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from hebb.cli.commands import kb as kb_cli

    monkeypatch.setenv("AHM_HOME", str(tmp_path))
    data_dir = tmp_path / "knowledge" / "data"
    data_dir.mkdir(parents=True)
    (data_dir / "daemon-stderr.log").write_text("\n".join(f"line-{i}" for i in range(1, 21)) + "\n", encoding="utf-8")
    (data_dir / "warmup.log").write_text("warmup-alpha\nwarmup-beta\n", encoding="utf-8")

    runner = CliRunner()
    res = runner.invoke(kb_cli.kb_cmd, ["logs", "--lines", "3"])
    assert res.exit_code == 0, res.output
    assert "line-18" in res.output
    assert "line-20" in res.output
    assert "line-1\n" not in res.output

    res_w = runner.invoke(kb_cli.kb_cmd, ["logs", "--warmup"])
    assert res_w.exit_code == 0, res_w.output
    assert "warmup-alpha" in res_w.output
    assert "warmup-beta" in res_w.output


def test_kb_backup_subcommand_invokes_hot_backup(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from akari_mem import backup as backup_mod
    from hebb.cli.commands import kb as kb_cli

    monkeypatch.setenv("AHM_HOME", str(tmp_path))
    monkeypatch.delenv("AKARI_MEM_HOME", raising=False)
    monkeypatch.delenv("AKARI_MEM_DATA_DIR", raising=False)

    db_path = tmp_path / "knowledge" / "data" / "akari-mem.db"
    _create_minimal_akari_db(db_path)

    calls: list[str] = []
    real_create = backup_mod.create_backup
    real_verify = backup_mod.verify_backup

    def spy_create(*args: Any, **kwargs: Any) -> dict[str, Any]:
        calls.append("create_backup")
        return real_create(*args, **kwargs)

    def spy_verify(*args: Any, **kwargs: Any) -> bool:
        calls.append("verify_backup")
        return real_verify(*args, **kwargs)

    monkeypatch.setattr(backup_mod, "create_backup", spy_create)
    monkeypatch.setattr(backup_mod, "verify_backup", spy_verify)

    runner = CliRunner()
    result = runner.invoke(kb_cli.kb_cmd, ["backup"])
    assert result.exit_code == 0, result.output
    assert calls == ["create_backup", "verify_backup"]
    assert "verified" in result.output.lower()

    backups_dir = tmp_path / "knowledge" / "backups"
    snapshots = list(backups_dir.glob("akari-mem-*.db"))
    assert len(snapshots) == 1
    assert str(snapshots[0]) in result.output

    # Missing DB fails with ClickException (non-zero exit)
    db_path.unlink()
    missing_res = runner.invoke(kb_cli.kb_cmd, ["backup"])
    assert missing_res.exit_code != 0


@pytest.mark.parametrize("subcmd", ["migrate", "rebuild", "rebuild-fts"])
def test_kb_offline_commands_refuse_when_daemon_running(
    subcmd: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from hebb.cli.commands import kb as kb_cli

    monkeypatch.setenv("AHM_HOME", str(tmp_path))

    class _AlwaysRunningClient:
        def __init__(self, host: str = "127.0.0.1", port: int = 37801, auto_spawn: bool = True, **_k: Any) -> None:
            assert auto_spawn is False
            self.base_url = f"http://{host}:{port}"

        def is_running(self, timeout: float = 2.0) -> bool:
            return True

    monkeypatch.setattr("akari_mem.daemon_client.DaemonClient", _AlwaysRunningClient)
    monkeypatch.setattr(
        "akari_mem.store.MemoryStore",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("MemoryStore must not open while daemon runs")),
    )

    runner = CliRunner()
    result = runner.invoke(kb_cli.kb_cmd, [subcmd])
    assert result.exit_code != 0
    assert "running" in result.output.lower()


def test_kb_offline_commands_run_when_daemon_stopped(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from hebb.cli.commands import kb as kb_cli

    monkeypatch.setenv("AHM_HOME", str(tmp_path))

    class _StoppedClient:
        def __init__(self, host: str = "127.0.0.1", port: int = 37801, auto_spawn: bool = True, **_k: Any) -> None:
            assert auto_spawn is False
            self.base_url = f"http://{host}:{port}"

        def is_running(self, timeout: float = 2.0) -> bool:
            return False

    events: list[str] = []

    class _FakeStore:
        def __init__(self, data_dir: str, embedding_provider: Any = None, **_k: Any) -> None:
            self.data_dir = data_dir
            events.append("store_init")

        def rebuild_vectors(self) -> None:
            events.append("rebuild_vectors")

        def rebuild_fts(self) -> None:
            events.append("rebuild_fts")

    monkeypatch.setattr("akari_mem.daemon_client.DaemonClient", _StoppedClient)
    monkeypatch.setattr("akari_mem.embeddings.create_provider", lambda _cfg: object())
    monkeypatch.setattr("akari_mem.store.MemoryStore", _FakeStore)
    monkeypatch.setattr(
        "akari_mem.migrate.migrate_from_claude_mem",
        lambda store, db_path=None: events.append(f"migrate:{db_path}"),
    )

    runner = CliRunner()
    assert runner.invoke(kb_cli.kb_cmd, ["rebuild"]).exit_code == 0
    assert runner.invoke(kb_cli.kb_cmd, ["rebuild-fts"]).exit_code == 0
    assert runner.invoke(kb_cli.kb_cmd, ["migrate"]).exit_code == 0
    assert "rebuild_vectors" in events
    assert "rebuild_fts" in events
    assert any(e.startswith("migrate:") for e in events)


# ---------------------------------------------------------------------------
# 3. status, doctor, and service --with-kb + isolated AHM_HOME lifecycle
# ---------------------------------------------------------------------------


def test_status_and_doctor_display_kb_sidecar_readonly(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("AHM_HOME", str(tmp_path))
    monkeypatch.delenv("HEBB_HOME", raising=False)
    mem_dir = tmp_path / "memory"
    mem_dir.mkdir(parents=True)
    (mem_dir / "hebb.json").write_text(json.dumps({"port": 18321, "embedding_enabled": False}), encoding="utf-8")

    # Fake OS service manager
    class _FakeMgr:
        display_name = "launchd (user)"
        install_path = None
        logs_hint = ""
        manage_hints: list[str] = []

        def status(self) -> sm.ServiceStatus:
            return sm.ServiceStatus(installed=True, running=True, detail="pid = 123")

    class _FakeResp:
        def __init__(self, data: dict[str, Any]) -> None:
            self._data = data

        def json(self) -> dict[str, Any]:
            return self._data

    def fake_get(url: str, timeout: float = 5.0) -> _FakeResp:
        if url.endswith("/health"):
            return _FakeResp({"status": "ok", "version": "0.3.0"})
        return _FakeResp(
            {
                "scheduler": {"running": False},
                "rerank": {
                    "enabled": True,
                    "provider": "knowledge",
                    "model": "BAAI/bge-reranker-v2-m3",
                    "available": True,
                },
            }
        )

    class _FakeKBClient:
        def __init__(self, host: str = "127.0.0.1", port: int = 37801, auto_spawn: bool = True, **_k: Any) -> None:
            assert auto_spawn is False
            self.base_url = f"http://{host}:{port}"

        def is_running(self, timeout: float = 1.0) -> bool:
            return True

        def get_stats(self) -> dict[str, Any]:
            return {
                "total": 12,
                "index_queue_size": 1,
                "embedding": "BAAI/bge-m3",
                "rerank": "BAAI/bge-reranker-v2-m3",
                "models_loaded": True,
                "warmup": "ready",
            }

    monkeypatch.setattr(status_cli, "get_manager", lambda: _FakeMgr())
    monkeypatch.setattr(status_cli, "resolve_server_url", lambda: "http://127.0.0.1:18321")
    monkeypatch.setattr(status_cli.httpx, "get", fake_get)
    monkeypatch.setattr(doctor_cli.httpx, "get", fake_get)
    monkeypatch.setattr(sm, "get_manager", lambda *a, **k: _FakeMgr())
    monkeypatch.setattr("akari_mem.daemon_client.DaemonClient", _FakeKBClient)
    monkeypatch.setattr(doctor_cli.shutil, "which", lambda _n: None)

    runner = CliRunner()
    st_res = runner.invoke(status_cli.status_cmd, [])
    assert st_res.exit_code == 0, st_res.output
    assert "18321" in st_res.output
    assert "37801" in st_res.output
    assert "akari-mem" in st_res.output.lower() or "sidecar" in st_res.output.lower()

    doc_res = runner.invoke(doctor_cli.doctor_cmd, [])
    assert doc_res.exit_code == 0, doc_res.output
    assert "37801" in doc_res.output
    assert "sidecar" in doc_res.output.lower() or "knowledge" in doc_res.output.lower()
    assert "Reranker" in doc_res.output
    assert "bge-reranker-v2-m3" in doc_res.output


def test_service_start_stop_restart_with_kb_flag_and_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AHM_HOME", raising=False)
    monkeypatch.delenv("HEBB_HOME", raising=False)
    events: list[str] = []

    class _InstalledMgr:
        display_name = "fake"
        install_path = None
        logs_hint = ""
        manage_hints: list[str] = []

        def start(self) -> None:
            events.append("hebb:start")

        def stop(self) -> None:
            events.append("hebb:stop")

        def restart(self) -> None:
            events.append("hebb:restart")

        def status(self) -> sm.ServiceStatus:
            return sm.ServiceStatus(installed=True, running=True, detail="ok")

    monkeypatch.setattr(service_cli, "get_manager", lambda scope: _InstalledMgr())
    monkeypatch.setattr(service_cli, "_wait_until_healthy", lambda url, **_: True)
    monkeypatch.setattr(service_cli, "resolve_server_url", lambda: "http://127.0.0.1:18321")
    monkeypatch.setattr(service_cli, "_start_kb_sidecar", lambda: events.append("kb:start"))
    monkeypatch.setattr(service_cli, "_stop_kb_sidecar", lambda: events.append("kb:stop"))

    runner = CliRunner()
    assert runner.invoke(service_cli.service_cmd, ["start", "--with-kb"]).exit_code == 0
    assert runner.invoke(service_cli.service_cmd, ["stop", "--with-kb"]).exit_code == 0
    assert runner.invoke(service_cli.service_cmd, ["restart", "--with-kb"]).exit_code == 0
    assert events == ["hebb:start", "kb:start", "hebb:stop", "kb:stop", "hebb:restart", "kb:stop", "kb:start"]

    # Also honors settings.manage_kb_with_service == True without --with-kb flag
    events.clear()
    monkeypatch.setattr("hebb.config.loader.load_settings", lambda *_a, **_k: Settings(manage_kb_with_service=True))
    assert runner.invoke(service_cli.service_cmd, ["start"]).exit_code == 0
    assert events == ["hebb:start", "kb:start"]


def test_service_isolated_ahm_home_local_server_start_and_stop(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    ahm_home = tmp_path / "isolated_ahm"
    mem_home = ahm_home / "memory"
    mem_home.mkdir(parents=True)
    (mem_home / "hebb.json").write_text(json.dumps({"host": "127.0.0.1", "port": 19321}), encoding="utf-8")
    monkeypatch.setenv("AHM_HOME", str(ahm_home))
    monkeypatch.delenv("HEBB_HOME", raising=False)
    monkeypatch.delenv("HEBB_URL", raising=False)

    class _UninstalledMgr:
        display_name = "launchd (user)"

        def status(self) -> sm.ServiceStatus:
            return sm.ServiceStatus(installed=False, running=False, detail="not installed")

        def start(self) -> None:
            raise AssertionError("OS manager.start must not be called for uninstalled isolated AHM_HOME")

    spawned: dict[str, Any] = {}

    class _FakeProc:
        pid = 424242

        def poll(self) -> int | None:
            return None

    def fake_popen(cmd: list[str], **kwargs: Any) -> _FakeProc:
        spawned["cmd"] = cmd
        spawned["kwargs"] = kwargs
        return _FakeProc()

    monkeypatch.setattr(service_cli, "get_manager", lambda scope: _UninstalledMgr())
    monkeypatch.setattr(service_cli.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(service_cli, "_wait_until_healthy", lambda url, **_: True)

    runner = CliRunner()
    res_start = runner.invoke(service_cli.service_cmd, ["start"])
    assert res_start.exit_code == 0, res_start.output
    assert spawned["cmd"][:4] == [sys.executable, "-m", "hebb.cli.main", "_serve"]
    assert "--port" in spawned["cmd"] and "19321" in spawned["cmd"]
    assert "--home" in spawned["cmd"] and str(mem_home.resolve()) in spawned["cmd"]
    assert spawned["kwargs"].get("start_new_session") is True

    pid_file = mem_home / "hebb.pid"
    assert pid_file.read_text(encoding="utf-8").strip() == "424242"
    assert (mem_home / "logs" / "server.log").exists()

    # Stop sends SIGTERM after verifying PID, waits, and removes PID file
    killed: list[tuple[int, int]] = []
    alive_state = {"alive": True}
    verify_calls: list[tuple[int, int | None, Path | None]] = []

    def fake_kill(pid: int, sig: int) -> None:
        killed.append((pid, sig))
        if sig == signal.SIGTERM:
            alive_state["alive"] = False

    def fake_is_serve(
        pid: int,
        *,
        expected_port: int | None = None,
        hebb_home: Path | None = None,
    ) -> bool:
        verify_calls.append((pid, expected_port, hebb_home))
        return pid == 424242 and expected_port == 19321 and hebb_home == mem_home.resolve()

    monkeypatch.setattr(service_cli, "_pid_alive", lambda pid: alive_state["alive"])
    monkeypatch.setattr(service_cli, "_is_hebb_serve_process", fake_is_serve)
    monkeypatch.setattr(service_cli.os, "kill", fake_kill)

    res_stop = runner.invoke(service_cli.service_cmd, ["stop"])
    assert res_stop.exit_code == 0, res_stop.output
    assert (424242, signal.SIGTERM) in killed
    assert verify_calls
    assert not pid_file.exists()


# ---------------------------------------------------------------------------
# 3b. Hardening regressions: PID safety, AHM_HOME isolation, Windows logs, kb stop/backup
# ---------------------------------------------------------------------------


def test_is_hebb_serve_process_verifies_workspace_port_home_and_non_posix(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    real_get_cmdline = service_cli._get_process_cmdline
    ws_a = tmp_path / "ws alpha" / "memory"
    ws_b = tmp_path / "ws beta" / "memory"
    ws_a.mkdir(parents=True)
    ws_b.mkdir(parents=True)

    monkeypatch.setattr(service_cli, "_pid_alive", lambda _pid: True)

    # Exact match for this workspace (including spaces in path)
    monkeypatch.setattr(
        service_cli,
        "_get_process_cmdline",
        lambda _pid: f"/usr/bin/python -m hebb.cli.main _serve --host 127.0.0.1 --port 19321 --home {ws_a.resolve()}",
    )
    assert service_cli._is_hebb_serve_process(1234, expected_port=19321, hebb_home=ws_a) is True
    # Wrong port or wrong workspace must NOT match
    assert service_cli._is_hebb_serve_process(1234, expected_port=8321, hebb_home=ws_a) is False
    assert service_cli._is_hebb_serve_process(1234, expected_port=19321, hebb_home=ws_b) is False

    # Production com.hebb.server invocation must NOT match
    monkeypatch.setattr(service_cli, "_get_process_cmdline", lambda _pid: "/usr/local/bin/hebb _serve")
    assert service_cli._is_hebb_serve_process(1234, expected_port=19321, hebb_home=ws_a) is False

    # Generic uvicorn / unrelated process must NOT match
    monkeypatch.setattr(service_cli, "_get_process_cmdline", lambda _pid: "python -m uvicorn hebb.app:app --port 19321")
    assert service_cli._is_hebb_serve_process(1234, expected_port=19321, hebb_home=ws_a) is False

    # Non-POSIX fails closed when cmdline lookup fails (never blindly returns True)
    monkeypatch.setattr(service_cli, "_get_process_cmdline", real_get_cmdline)
    monkeypatch.setattr(service_cli.os, "name", "nt")
    monkeypatch.setattr(service_cli.subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(OSError("no tool")))
    assert service_cli._get_process_cmdline(1234) is None
    assert service_cli._is_hebb_serve_process(1234, expected_port=19321, hebb_home=ws_a) is False


def test_stop_local_server_rechecks_pid_before_sigkill_and_handles_errors(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "hebb.json").write_text(json.dumps({"port": 19400}), encoding="utf-8")
    pid_file = ws / "hebb.pid"

    # Case 1: PID reused during SIGTERM wait -> must NOT send SIGKILL
    pid_file.write_text("55555\n", encoding="utf-8")
    signals_sent: list[int] = []
    checks = {"count": 0}

    def fake_verify_reused(pid: int, *, expected_port: int | None = None, hebb_home: Path | None = None) -> bool:
        checks["count"] += 1
        return checks["count"] == 1  # True before SIGTERM, False before SIGKILL (PID reused)

    monkeypatch.setattr(service_cli, "_is_hebb_serve_process", fake_verify_reused)
    monkeypatch.setattr(service_cli, "_pid_alive", lambda _pid: True)
    monkeypatch.setattr(service_cli.os, "kill", lambda _pid, sig: signals_sent.append(sig))
    monkeypatch.setattr(service_cli.time, "sleep", lambda _s: None)

    assert service_cli._stop_local_server(ws, timeout=0.0) is True
    assert signals_sent == [signal.SIGTERM]
    assert not pid_file.exists()

    # Case 2: SIGKILL raises PermissionError -> raises ServiceError and preserves hebb.pid
    pid_file.write_text("55556\n", encoding="utf-8")

    def fake_kill_perm(_pid: int, sig: int) -> None:
        if sig == signal.SIGKILL:
            raise PermissionError("operation not permitted")

    monkeypatch.setattr(service_cli, "_is_hebb_serve_process", lambda _p, **_k: True)
    monkeypatch.setattr(service_cli, "_pid_alive", lambda _pid: True)
    monkeypatch.setattr(service_cli.os, "kill", fake_kill_perm)

    with pytest.raises(sm.ServiceError, match="force-stop"):
        service_cli._stop_local_server(ws, timeout=0.0)
    assert pid_file.exists()

    # Case 3: Process stays alive after SIGKILL deadline -> raises ServiceError and preserves hebb.pid
    pid_file.write_text("55557\n", encoding="utf-8")
    monkeypatch.setattr(service_cli.os, "kill", lambda _pid, _sig: None)

    with pytest.raises(sm.ServiceError, match="did not terminate"):
        service_cli._stop_local_server(ws, timeout=0.0)
    assert pid_file.exists()


def test_ahm_home_and_workspace_settings_ignore_stray_cwd_config(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from hebb.config.loader import load_settings

    stray_cwd = tmp_path / "stray_cwd"
    stray_cwd.mkdir()
    (stray_cwd / "hebb.json").write_text(json.dumps({"port": 8321, "host": "0.0.0.0"}), encoding="utf-8")
    monkeypatch.chdir(stray_cwd)

    ahm_root = tmp_path / "isolated_ahm"
    monkeypatch.delenv("HEBB_HOME", raising=False)
    monkeypatch.delenv("HEBB_URL", raising=False)
    monkeypatch.setenv("AHM_HOME", str(ahm_root))

    # 1. find_config_file & load_settings must ignore stray cwd/hebb.json when AHM_HOME is set
    assert find_config_file() is None
    settings = load_settings()
    assert settings.port == 18321
    assert settings.home_dir == (ahm_root / "memory").resolve()

    # 2. HEBB_HOME also ignores stray cwd/hebb.json
    hebb_root = tmp_path / "isolated_hebb"
    monkeypatch.setenv("HEBB_HOME", str(hebb_root))
    assert find_config_file() is None
    hebb_settings = load_settings()
    assert hebb_settings.port == 18321
    assert hebb_settings.home_dir == hebb_root.resolve()

    # 3. _load_workspace_settings without hebb_home/hebb.json ignores stray cwd/hebb.json even without env vars
    monkeypatch.delenv("HEBB_HOME", raising=False)
    monkeypatch.delenv("AHM_HOME", raising=False)
    fresh_ws = tmp_path / "fresh_ws"
    fresh_ws.mkdir()
    bind_host, port, probe_url = service_cli._load_workspace_settings(fresh_ws)
    assert port == 18321
    assert probe_url == "http://127.0.0.1:18321"
    assert bind_host == Settings().host


def test_os_service_matches_home_fails_closed_when_registered_home_unreadable(tmp_path: Path) -> None:
    target = tmp_path / "custom_home"
    target.mkdir()

    class _UnreadableMgr:
        def status(self) -> sm.ServiceStatus:
            return sm.ServiceStatus(installed=True, running=True, detail="ok")

        def _registered_home(self) -> str | None:
            return None

    class _NoRegMethodMgr:
        def status(self) -> sm.ServiceStatus:
            return sm.ServiceStatus(installed=True, running=True, detail="ok")

    assert service_cli._os_service_matches_home(_UnreadableMgr(), target) is False  # type: ignore[arg-type]
    assert service_cli._os_service_matches_home(_NoRegMethodMgr(), target) is False  # type: ignore[arg-type]


def test_windows_task_manager_isolates_log_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "AppData"))
    monkeypatch.setattr(sm, "hebb_command", lambda: ["C:\\Python\\hebb.exe"])
    mgr = sm.WindowsTaskManager(scope="user", home=tmp_path)

    assert mgr.logs_hint == r"%TEMP%\akari-hebb-mem.log"
    wrapper = mgr._wrapper_script()
    content = wrapper.read_text(encoding="utf-8")
    assert r'"%TEMP%\akari-hebb-mem.log"' in content
    assert r'"%TEMP%\akari-hebb-mem.err"' in content
    assert r"hebb.log" not in content
    assert r"hebb.err" not in content


def test_stop_kb_sidecar_fails_when_daemon_rejects_or_stays_running(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from akari_mem.daemon_client import DaemonError
    from hebb.cli.commands import kb as kb_cli

    monkeypatch.setenv("AHM_HOME", str(tmp_path))
    monkeypatch.setattr(kb_cli.time, "sleep", lambda _s: None)

    # Case 1: Daemon rejects shutdown with HTTP error and remains running
    class _RejectingClient:
        def __init__(self, host: str = "127.0.0.1", port: int = 37801, auto_spawn: bool = True, **_k: Any) -> None:
            self.base_url = f"http://{host}:{port}"

        def is_running(self, timeout: float = 2.0) -> bool:
            return True

        def shutdown(self) -> dict[str, Any]:
            raise DaemonError("HTTP 500 on POST /shutdown: internal error")

    monkeypatch.setattr("akari_mem.daemon_client.DaemonClient", _RejectingClient)
    runner = CliRunner()
    res1 = runner.invoke(kb_cli.kb_cmd, ["stop"])
    assert res1.exit_code != 0
    assert "stopped" not in res1.output.lower()
    assert "rejected shutdown" in res1.output.lower()

    # Case 2: shutdown() returns ok, but daemon stays hung past wait window
    class _StuckClient:
        def __init__(self, host: str = "127.0.0.1", port: int = 37801, auto_spawn: bool = True, **_k: Any) -> None:
            self.base_url = f"http://{host}:{port}"

        def is_running(self, timeout: float = 2.0) -> bool:
            return True

        def shutdown(self) -> dict[str, Any]:
            return {"status": "shutting_down"}

    monkeypatch.setattr("akari_mem.daemon_client.DaemonClient", _StuckClient)
    with pytest.raises(Exception, match="did not stop"):
        kb_cli.stop_kb_sidecar(wait_seconds=0.0)

    # Case 3: Connection drops during shutdown() but daemon actually stops -> succeeds cleanly
    class _DropOnShutdownClient:
        def __init__(self, host: str = "127.0.0.1", port: int = 37801, auto_spawn: bool = True, **_k: Any) -> None:
            self.base_url = f"http://{host}:{port}"
            self._running = True

        def is_running(self, timeout: float = 2.0) -> bool:
            return self._running

        def shutdown(self) -> dict[str, Any]:
            self._running = False
            raise DaemonError("Daemon unreachable on POST /shutdown: RemoteDisconnected")

    monkeypatch.setattr("akari_mem.daemon_client.DaemonClient", _DropOnShutdownClient)
    was_running, url = kb_cli.stop_kb_sidecar(wait_seconds=0.1)
    assert was_running is True
    assert url == "http://127.0.0.1:37801"


def test_kb_backup_handles_oserror_as_click_exception(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from akari_mem import backup as backup_mod
    from hebb.cli.commands import kb as kb_cli

    monkeypatch.setenv("AHM_HOME", str(tmp_path))
    monkeypatch.delenv("AKARI_MEM_HOME", raising=False)
    monkeypatch.delenv("AKARI_MEM_DATA_DIR", raising=False)

    db_path = tmp_path / "knowledge" / "data" / "akari-mem.db"
    _create_minimal_akari_db(db_path)

    # Real create_backup() fails in out_dir.mkdir() when a parent component is a regular file
    blocking_file = tmp_path / "not_a_dir"
    blocking_file.write_text("file", encoding="utf-8")
    runner = CliRunner()
    real_res = runner.invoke(kb_cli.kb_cmd, ["backup", "--output", str(blocking_file / "nested")])
    assert real_res.exit_code != 0
    assert isinstance(real_res.exception, SystemExit)
    assert "backup failed" in real_res.output.lower()

    # Also handle PermissionError from create_backup cleanly
    def fake_create_backup(*_a: Any, **_k: Any) -> dict[str, Any]:
        raise PermissionError("Read-only file system")

    monkeypatch.setattr(backup_mod, "create_backup", fake_create_backup)

    res = runner.invoke(kb_cli.kb_cmd, ["backup", "--output", str(tmp_path / "blocked")])
    assert res.exit_code != 0
    assert res.exception is not None
    assert isinstance(res.exception, SystemExit)
    assert "backup failed" in res.output.lower()
    assert "read-only file system" in res.output.lower()


def test_doctor_model_check_accepts_knowledge_and_api_providers(monkeypatch: pytest.MonkeyPatch) -> None:
    from rich.table import Table

    from hebb.cli.commands import doctor as doctor_cli
    from hebb.config.settings import Settings

    def _boom(_model: str) -> bool:
        raise AssertionError("is_model_cached should not be called for remote/knowledge providers")

    monkeypatch.setattr(doctor_cli, "is_model_cached", _boom)

    kb_table = Table()
    kb_table.add_column("Check")
    kb_table.add_column("Status")
    kb_table.add_column("Details")
    doctor_cli._add_model_check(
        kb_table,
        Settings(
            embedding_enabled=True,
            embedding_provider="knowledge",
            embedding_model="BAAI/bge-m3",
            embedding_dim=1024,
            akari_mem_url="http://127.0.0.1:37801",
        ),
    )
    assert kb_table.columns[1]._cells == ["[OK]"]
    assert "knowledge sidecar" in str(kb_table.columns[2]._cells[0])
    assert "37801" in str(kb_table.columns[2]._cells[0])

    api_table = Table()
    api_table.add_column("Check")
    api_table.add_column("Status")
    api_table.add_column("Details")
    doctor_cli._add_model_check(
        api_table,
        Settings(
            embedding_enabled=True,
            embedding_provider="api",
            embedding_model="text-embedding-3-small",
            embedding_dim=1536,
        ),
    )
    assert api_table.columns[1]._cells == ["[OK]"]
    assert "api" in str(api_table.columns[2]._cells[0])


def test_hebb_device_ensure_hf_hub_compat_restores_missing_httpx(monkeypatch: pytest.MonkeyPatch) -> None:
    import types

    import httpx

    from hebb.utils.device import ensure_hf_hub_compat

    fake_hf_pkg = types.ModuleType("huggingface_hub")
    fake_hf_utils = types.ModuleType("huggingface_hub.utils")
    fake_hf_pkg.utils = fake_hf_utils  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf_pkg)
    monkeypatch.setitem(sys.modules, "huggingface_hub.utils", fake_hf_utils)
    assert not hasattr(fake_hf_utils, "httpx")
    ensure_hf_hub_compat()
    assert getattr(fake_hf_utils, "httpx", None) is httpx


# ---------------------------------------------------------------------------
# 4. macOS MCP Launcher Scripts
# ---------------------------------------------------------------------------


def test_macos_mcp_launcher_scripts_exist_and_executable() -> None:
    repo_root = Path(__file__).resolve().parents[4]
    hebb_script = repo_root / "run-macos-hebb-mcp.sh"
    kb_script = repo_root / "run-macos-kb-mcp.sh"

    for script, expected_bin in [
        (hebb_script, "ahm-hebb-mcp"),
        (kb_script, "ahm-kb-mcp"),
    ]:
        assert script.is_file(), f"Missing launcher script: {script}"
        mode = script.stat().st_mode
        assert bool(mode & stat.S_IXUSR), f"Launcher script must be executable: {script}"
        text = script.read_text(encoding="utf-8")
        assert expected_bin in text
        assert "AHM_HOME" in text
        syntax = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True, check=False)
        assert syntax.returncode == 0, syntax.stderr

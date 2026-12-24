"""hebb service — install and control the Hebb Mind background service.

The OS service manager (launchd / systemd / Task Scheduler) is the primary
lifecycle backend for Hebb Mind. When an isolated ``AHM_HOME`` or ``HEBB_HOME``
workspace is configured and no OS service is registered for that custom home,
``service start`` / ``stop`` / ``restart`` transparently manage a
workspace-local detached server via ``<hebb_home>/hebb.pid`` and
``<hebb_home>/logs/server.log``.

Defaults are no-admin (``--scope user``):
  * macOS:   LaunchAgent in ``~/Library/LaunchAgents``
  * Linux:   systemd ``--user`` unit in ``~/.config/systemd/user``
  * Windows: per-user Scheduled Task (interactive logon, LeastPrivilege)

Use ``--scope system`` for system-wide auto-start; that path requires
admin/sudo elevation and Hebb Mind will prompt for it.
"""

from __future__ import annotations

import os
import re
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import click
import httpx
from rich.console import Console

from hebb.cli._url import resolve_server_url
from hebb.cli.commands.kb import start_kb_sidecar, stop_kb_sidecar
from hebb.utils.service_manager import (
    HomeConflictError,
    ServiceError,
    ServiceManager,
    ServiceNotInstalledError,
    UnsupportedPlatformError,
    get_manager,
    resolve_service_home,
)

console = Console()


def _wait_until_healthy(url: str, attempts: int = 30, interval: float = 0.5) -> bool:
    """Poll ``/health`` until the server responds or attempts run out."""
    for _ in range(attempts):
        try:
            httpx.get(f"{url}/health", timeout=2)
            return True
        except (
            httpx.ConnectError,
            httpx.RemoteProtocolError,
            httpx.ReadError,
            httpx.ReadTimeout,
            httpx.ConnectTimeout,
        ):
            time.sleep(interval)
    return False


def _scope_option(default: str = "user") -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    return click.option(
        "--scope",
        type=click.Choice(["user", "system"]),
        default=default,
        show_default=True,
        help="Install as a per-user service (no admin) or system-wide (requires admin/sudo).",
    )


def _with_kb_option() -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    return click.option(
        "--with-kb",
        is_flag=True,
        default=False,
        help="Also start/stop/restart the Akari-Mem knowledge sidecar daemon.",
    )


def _print_post_install(manager: ServiceManager, url: str) -> None:
    console.print(f"  Web Console:  [cyan]{url}/[/]")
    console.print("  →             [cmd]hebb console[/] (open in browser)")
    if manager.logs_hint:
        console.print(f"  Logs:         [cmd]{manager.logs_hint}[/]")
    for hint in manager.manage_hints:
        console.print(f"  →             [cmd]{hint}[/]")


def _print_service_error(err: ServiceError) -> None:
    console.print(f"[red]{err}[/]")
    raise SystemExit(1)


def _should_manage_kb(with_kb: bool) -> bool:
    """Return True when --with-kb is passed or settings.manage_kb_with_service is enabled."""
    if with_kb:
        return True
    try:
        from hebb.config.loader import load_settings

        return bool(load_settings().manage_kb_with_service)
    except Exception:
        return False


def _start_kb_sidecar() -> None:
    """Start the Akari-Mem KB sidecar and report status."""
    info = start_kb_sidecar()
    console.print(f"[green]Akari-Mem sidecar is running[/] at {info['url']}")


def _stop_kb_sidecar() -> None:
    """Stop the Akari-Mem KB sidecar and report status."""
    was_running, url = stop_kb_sidecar()
    if was_running:
        console.print(f"[green]Akari-Mem sidecar stopped[/] ({url}).")
    else:
        console.print(f"[yellow]Akari-Mem sidecar is not running[/] ({url}).")


# ---------------------------------------------------------------------------
# Workspace-local detached server helpers (for isolated AHM_HOME / HEBB_HOME)
# ---------------------------------------------------------------------------


def _has_custom_home_env() -> bool:
    """Return True when HEBB_HOME or AHM_HOME is explicitly configured in the environment."""
    return bool(os.environ.get("HEBB_HOME", "").strip() or os.environ.get("AHM_HOME", "").strip())


def _os_service_matches_home(manager: ServiceManager, target_home: Path) -> bool:
    """Return True only if the OS service is installed and verified to bind *target_home*."""
    state = manager.status()
    if not state.installed:
        return False
    reg_fn = getattr(manager, "_registered_home", None)
    if not callable(reg_fn):
        return False
    registered = reg_fn()
    if not registered:
        return False
    try:
        return Path(str(registered)).expanduser().resolve() == target_home.resolve()
    except OSError:
        return False


def _use_workspace_local(manager: ServiceManager) -> Path | None:
    """Return the isolated workspace path when local detached management applies, else None."""
    if not _has_custom_home_env():
        return None
    target_home = resolve_service_home()
    if _os_service_matches_home(manager, target_home):
        return None
    return target_home


def _pid_alive(pid: int) -> bool:
    """Check whether *pid* currently exists."""
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _get_process_cmdline(pid: int) -> str | None:
    """Return the OS command line for *pid*, or ``None`` if unavailable (fail closed)."""
    if os.name == "posix":
        try:
            res = subprocess.run(
                ["ps", "-p", str(pid), "-o", "command="],
                capture_output=True,
                text=True,
                check=False,
                timeout=3,
            )
        except Exception:
            return None
        if res.returncode != 0:
            return None
        return res.stdout.strip() or None

    if os.name == "nt":
        for cmd in (
            [
                "powershell",
                "-NoProfile",
                "-Command",
                f"(Get-CimInstance Win32_Process -Filter 'ProcessId={pid}').CommandLine",
            ],
            ["wmic", "process", "where", f"ProcessId={pid}", "get", "CommandLine", "/VALUE"],
        ):
            try:
                res = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=3)
            except Exception:
                continue
            if res.returncode != 0:
                continue
            out = res.stdout.strip()
            if not out:
                continue
            if cmd[0] == "wmic":
                for line in out.splitlines():
                    if line.startswith("CommandLine="):
                        val = line[len("CommandLine=") :].strip()
                        if val:
                            return val
            else:
                return out
        return None

    return None


def _extract_home_arg(cmdline: str) -> str | None:
    """Extract the ``--home`` argument value from a process command line."""
    match = re.search(r"(?:^|\s)--home(?:=|\s+)(.+)$", cmdline)
    if not match:
        return None
    tail = match.group(1).strip()
    if not tail:
        return None
    if tail[0] in ('"', "'"):
        quote = tail[0]
        end = tail.find(quote, 1)
        if end == -1:
            return None
        return tail[1:end]
    return re.split(r"\s+--\w+", tail, maxsplit=1)[0].strip() or None


def _is_hebb_serve_process(
    pid: int,
    *,
    expected_port: int | None = None,
    hebb_home: Path | None = None,
) -> bool:
    """Verify *pid* belongs to this workspace's Hebb ``_serve`` process before signalling it."""
    if not _pid_alive(pid):
        return False
    cmdline = _get_process_cmdline(pid)
    if not cmdline:
        return False
    cmdline_lower = cmdline.lower()
    if "hebb.cli.main" not in cmdline_lower:
        return False
    if not re.search(r"(?:^|\s)_serve(?:\s|$)", cmdline):
        return False
    if expected_port is not None:
        if not re.search(rf"(?:^|\s)--port(?:=|\s+){expected_port}(?:\s|$)", cmdline):
            return False
    if hebb_home is not None:
        home_arg = _extract_home_arg(cmdline)
        if not home_arg:
            return False
        try:
            if Path(home_arg).expanduser().resolve() != hebb_home.resolve():
                return False
        except OSError:
            return False
    return True


def _load_workspace_settings(hebb_home: Path) -> tuple[str, int, str]:
    """Load bind host, port, and probe URL for a workspace-local server."""
    from hebb.config.loader import load_settings
    from hebb.config.settings import Settings

    cfg_path = hebb_home / "hebb.json"
    settings = load_settings(cfg_path) if cfg_path.is_file() else Settings(home_dir=hebb_home.resolve())
    bind_host = settings.host
    port = settings.port
    env_url = os.environ.get("HEBB_URL", "").strip()
    if env_url:
        probe_url = env_url.rstrip("/")
    else:
        probe_host = "127.0.0.1" if bind_host in ("0.0.0.0", "") else bind_host
        probe_url = f"http://{probe_host}:{port}"
    return bind_host, port, probe_url


def _start_local_server(hebb_home: Path) -> str:
    """Spawn a detached workspace-local Hebb server using ``<hebb_home>/hebb.pid``."""
    resolved_home = hebb_home.resolve()
    resolved_home.mkdir(parents=True, exist_ok=True)
    logs_dir = resolved_home / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    pid_path = resolved_home / "hebb.pid"
    log_path = logs_dir / "server.log"

    bind_host, port, probe_url = _load_workspace_settings(resolved_home)

    # Check if already running under this workspace's PID file.
    if pid_path.is_file():
        try:
            existing_pid = int(pid_path.read_text(encoding="utf-8").strip())
        except (ValueError, OSError):
            existing_pid = 0
        if (
            existing_pid > 0
            and _is_hebb_serve_process(existing_pid, expected_port=port, hebb_home=resolved_home)
            and _wait_until_healthy(probe_url, attempts=1, interval=0.1)
        ):
            return probe_url
        pid_path.unlink(missing_ok=True)

    cmd = [
        sys.executable,
        "-m",
        "hebb.cli.main",
        "_serve",
        "--host",
        bind_host,
        "--port",
        str(port),
        "--home",
        str(resolved_home),
    ]
    env = dict(os.environ)
    env["HEBB_HOME"] = str(resolved_home)

    popen_kwargs: dict[str, Any] = {
        "stdin": subprocess.DEVNULL,
        "cwd": str(resolved_home),
        "env": env,
        "close_fds": True,
    }
    if os.name == "posix":
        popen_kwargs["start_new_session"] = True
    else:
        popen_kwargs["creationflags"] = 0x00000008 | 0x00000200

    with log_path.open("ab") as log_fh:
        popen_kwargs["stdout"] = log_fh
        popen_kwargs["stderr"] = subprocess.STDOUT
        proc = subprocess.Popen(cmd, **popen_kwargs)

    pid_path.write_text(f"{proc.pid}\n", encoding="utf-8")
    if proc.poll() is not None:
        pid_path.unlink(missing_ok=True)
        raise ServiceError(f"Workspace server exited early (code={proc.returncode}). Check {log_path}")
    return probe_url


def _stop_local_server(hebb_home: Path, *, timeout: float = 5.0) -> bool:
    """Stop a workspace-local server cleanly via SIGTERM -> wait -> SIGKILL."""
    resolved_home = hebb_home.resolve()
    pid_path = resolved_home / "hebb.pid"
    if not pid_path.is_file():
        return False

    try:
        pid = int(pid_path.read_text(encoding="utf-8").strip())
    except (ValueError, OSError):
        pid_path.unlink(missing_ok=True)
        return False
    if pid <= 0:
        pid_path.unlink(missing_ok=True)
        return False

    _, port, _ = _load_workspace_settings(resolved_home)
    if not _is_hebb_serve_process(pid, expected_port=port, hebb_home=resolved_home):
        pid_path.unlink(missing_ok=True)
        return False

    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        pid_path.unlink(missing_ok=True)
        return True
    except OSError as exc:
        raise ServiceError(f"Failed to stop workspace server (pid={pid}): {exc}") from exc

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and _pid_alive(pid):
        time.sleep(0.1)

    if _pid_alive(pid) and _is_hebb_serve_process(pid, expected_port=port, hebb_home=resolved_home):
        if hasattr(signal, "SIGKILL"):
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pid_path.unlink(missing_ok=True)
                return True
            except OSError as exc:
                raise ServiceError(f"Failed to force-stop workspace server (pid={pid}): {exc}") from exc

            kill_deadline = time.monotonic() + 1.0
            while time.monotonic() < kill_deadline and _pid_alive(pid):
                time.sleep(0.05)

    if _pid_alive(pid) and _is_hebb_serve_process(pid, expected_port=port, hebb_home=resolved_home):
        raise ServiceError(
            f"Workspace server (pid={pid}) did not terminate after stop timeout; "
            f"PID file preserved at {pid_path}"
        )

    pid_path.unlink(missing_ok=True)
    return True


@click.group("service")
def service_cmd() -> None:
    """Install and control the Hebb Mind background service."""


def _warn_if_venv() -> None:
    """Warn if hebb is installed inside a virtualenv and ask to proceed."""
    if sys.prefix == sys.base_prefix:
        return
    console.print(
        "[yellow]Warning:[/] hebb-mind is installed in a virtualenv:\n"
        f"  [dim]{sys.prefix}[/]\n\n"
        "  The background service will stop working if this virtualenv is\n"
        "  deleted or recreated. For a reliable setup, install globally:\n\n"
        "    [cmd]pip install hebb-mind[/]          (system Python)\n"
        "    [cmd]pipx install hebb-mind[/]         (isolated, recommended)\n"
    )
    if not click.confirm("Continue with virtualenv install?", default=False):
        raise SystemExit(0)


@service_cmd.command("install")
@_scope_option()
@click.option(
    "--home",
    type=click.Path(file_okay=False, dir_okay=True, path_type=str),
    default=None,
    help="Absolute workspace/home the service binds to. Defaults to $HEBB_HOME, $AHM_HOME/memory, "
    "or ~/.akari-hebb-mem/memory. Pinned into the unit so the daemon's DB is independent of the install directory.",
)
@click.option(
    "--force",
    is_flag=True,
    default=False,
    help="Re-point the service even if it is already installed against a different home.",
)
def service_install(scope: str, home: str | None, force: bool) -> None:
    """Install Hebb Mind as a background service and start it."""
    _warn_if_venv()

    resolved_home = resolve_service_home(home)
    try:
        manager = get_manager(scope=scope, home=resolved_home)  # type: ignore[arg-type]
    except UnsupportedPlatformError as exc:
        console.print(f"[red]{exc}[/]")
        raise SystemExit(1)

    console.print(f"[bold]Installing {manager.display_name} service...[/]")
    console.print(f"  Workspace: [cyan]{resolved_home}[/]")
    if manager.install_path:
        console.print(f"  Artifact: [dim]{manager.install_path}[/]")
    if scope == "system":
        console.print("  [yellow]System scope requires admin/sudo — you may be prompted.[/]")

    try:
        manager.install(force=force)
    except HomeConflictError as exc:
        console.print(f"[red]{exc}[/]")
        raise SystemExit(1)
    except ServiceError as exc:
        _print_service_error(exc)

    url = resolve_server_url()
    if _wait_until_healthy(url):
        console.print(f"[green]Hebb Mind is running[/] at {url}")
    else:
        console.print(f"[yellow]Service installed but {url}/health did not respond yet.[/]")
        console.print("  Check logs (above) or run: [cmd]hebb status[/]")
    _print_post_install(manager, url)


@service_cmd.command("uninstall")
@_scope_option()
def service_uninstall(scope: str) -> None:
    """Stop the service and remove its OS registration."""
    try:
        manager = get_manager(scope=scope)  # type: ignore[arg-type]
    except UnsupportedPlatformError as exc:
        console.print(f"[red]{exc}[/]")
        raise SystemExit(1)

    status = manager.status()
    if not status.installed:
        console.print("[yellow]Service is not installed.[/]")
        return

    try:
        manager.uninstall()
    except ServiceError as exc:
        _print_service_error(exc)
    console.print(f"[green]{manager.display_name} service uninstalled.[/]")


@service_cmd.command("start")
@_scope_option()
@_with_kb_option()
def service_start(scope: str, with_kb: bool) -> None:
    """Start the installed service (or workspace-local server for isolated AHM_HOME/HEBB_HOME)."""
    manager = _resolve_manager(scope)
    local_home = _use_workspace_local(manager)
    if local_home is not None:
        try:
            url = _start_local_server(local_home)
        except ServiceError as exc:
            _print_service_error(exc)
    else:
        try:
            manager.start()
        except ServiceNotInstalledError as exc:
            console.print(f"[yellow]{exc}[/]")
            raise SystemExit(1)
        except ServiceError as exc:
            _print_service_error(exc)
        url = resolve_server_url()

    if _wait_until_healthy(url):
        console.print(f"[green]Hebb Mind is running[/] at {url}")
    else:
        console.print("[yellow]Service started but health check did not respond yet.[/]")

    if _should_manage_kb(with_kb):
        _start_kb_sidecar()


@service_cmd.command("stop")
@_scope_option()
@_with_kb_option()
def service_stop(scope: str, with_kb: bool) -> None:
    """Stop the running service (leaves it installed)."""
    manager = _resolve_manager(scope)
    local_home = _use_workspace_local(manager)
    if local_home is not None:
        try:
            stopped = _stop_local_server(local_home)
        except ServiceError as exc:
            _print_service_error(exc)
        if stopped:
            console.print(f"[green]Workspace Hebb Mind server stopped[/] ({local_home}).")
        else:
            console.print(f"[yellow]Workspace Hebb Mind server is not running[/] ({local_home}).")
    else:
        try:
            manager.stop()
        except ServiceError as exc:
            _print_service_error(exc)
        console.print(f"[green]{manager.display_name} service stopped.[/]")

    if _should_manage_kb(with_kb):
        _stop_kb_sidecar()


@service_cmd.command("restart")
@_scope_option()
@_with_kb_option()
def service_restart(scope: str, with_kb: bool) -> None:
    """Restart the service."""
    manager = _resolve_manager(scope)
    local_home = _use_workspace_local(manager)
    if local_home is not None:
        try:
            _stop_local_server(local_home)
            url = _start_local_server(local_home)
        except ServiceError as exc:
            _print_service_error(exc)
    else:
        try:
            manager.restart()
        except ServiceNotInstalledError as exc:
            console.print(f"[yellow]{exc}[/]")
            raise SystemExit(1)
        except ServiceError as exc:
            _print_service_error(exc)
        url = resolve_server_url()

    if _wait_until_healthy(url):
        console.print(f"[green]Hebb Mind restarted[/] at {url}")
    else:
        console.print("[yellow]Restart issued but health check did not respond.[/]")

    if _should_manage_kb(with_kb):
        _stop_kb_sidecar()
        _start_kb_sidecar()


def _resolve_manager(scope: str) -> ServiceManager:
    try:
        return get_manager(scope=scope)  # type: ignore[arg-type]
    except UnsupportedPlatformError as exc:
        console.print(f"[red]{exc}[/]")
        raise SystemExit(1)

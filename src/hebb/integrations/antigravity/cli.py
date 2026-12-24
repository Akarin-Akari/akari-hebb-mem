"""CLI subcommands for Antigravity IDE / CLI hook integration."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import click

from hebb.utils.cli_paths import hebb_command, shell_quote
from hebb.utils.service_manager import resolve_service_home

_HOOK_KEY = "hebb-memory"
_DEFAULT_HOOKS_PATH = Path.home() / ".gemini" / "config" / "hooks.json"


def _build_hook_command(subcommand: str) -> str:
    hebb_argv = hebb_command()
    home = str(resolve_service_home())
    if hebb_argv[0] == "/usr/bin/env":
        argv = [*hebb_argv[:1], f"HEBB_HOME={home}", *hebb_argv[1:], "antigravity", subcommand]
    else:
        argv = ["/usr/bin/env", f"HEBB_HOME={home}", *hebb_argv, "antigravity", subcommand]
    return shell_quote(argv)


def _antigravity_hook_entry() -> dict[str, Any]:
    return {
        "SessionStart": [
            {
                "type": "command",
                "command": _build_hook_command("session-start"),
                "timeout": 10,
            }
        ],
        "PreInvocation": [
            {
                "type": "command",
                "command": _build_hook_command("pre-invocation"),
                "timeout": 10,
            }
        ],
        "Stop": [
            {
                "type": "command",
                "command": _build_hook_command("stop"),
                "timeout": 20,
            }
        ],
    }


def _load_hooks_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, OSError):
        return {}


@click.group("antigravity")
def antigravity() -> None:
    """Antigravity IDE and CLI integration (hooks)."""
    pass


@antigravity.command("install")
@click.option(
    "--hooks-path",
    type=click.Path(dir_okay=False, path_type=Path),
    default=_DEFAULT_HOOKS_PATH,
    show_default=True,
    help="Target Antigravity hooks.json file.",
)
def install_cmd(hooks_path: Path) -> None:
    """Install Hebb Mind lifecycle hooks into Antigravity hooks.json."""
    config = _load_hooks_json(hooks_path)
    config[_HOOK_KEY] = _antigravity_hook_entry()
    hooks_path.parent.mkdir(parents=True, exist_ok=True)
    hooks_path.write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    click.echo(f"Installed {_HOOK_KEY} hooks into {hooks_path}")


@antigravity.command("uninstall")
@click.option(
    "--hooks-path",
    type=click.Path(dir_okay=False, path_type=Path),
    default=_DEFAULT_HOOKS_PATH,
    show_default=True,
    help="Target Antigravity hooks.json file.",
)
def uninstall_cmd(hooks_path: Path) -> None:
    """Remove Hebb Mind lifecycle hooks from Antigravity hooks.json."""
    config = _load_hooks_json(hooks_path)
    if _HOOK_KEY not in config:
        click.echo(f"{_HOOK_KEY} is not configured in {hooks_path}")
        return
    config.pop(_HOOK_KEY, None)
    hooks_path.write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    click.echo(f"Removed {_HOOK_KEY} hooks from {hooks_path}")


@antigravity.command("session-start")
def session_start_cmd() -> None:
    """Handle Antigravity SessionStart hook."""
    from hebb.integrations.antigravity.hooks import handle_session_start

    handle_session_start()


@antigravity.command("pre-invocation")
def pre_invocation_cmd() -> None:
    """Handle Antigravity PreInvocation hook."""
    from hebb.integrations.antigravity.hooks import handle_pre_invocation

    handle_pre_invocation()


@antigravity.command("stop")
def stop_cmd() -> None:
    """Handle Antigravity Stop hook."""
    from hebb.integrations.antigravity.hooks import handle_stop

    handle_stop()

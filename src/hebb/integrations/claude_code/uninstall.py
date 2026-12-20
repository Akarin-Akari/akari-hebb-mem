"""hebb claude-code uninstall — remove hooks and MCP server from Claude Code."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import click

from hebb.integrations.claude_code.install import _is_hebb_hook


def _find_settings_path(scope: str) -> Path:
    if scope == "project":
        return Path.cwd() / ".claude" / "settings.json"
    else:
        return Path.home() / ".claude" / "settings.json"


def handle(scope: str) -> None:
    """Remove hebb hooks and MCP server from Claude Code settings."""
    _remove_mcp_with_claude_cli(scope)
    settings_path = _find_settings_path(scope)

    if not settings_path.is_file():
        click.echo(f"No settings found at {settings_path}")
        return

    try:
        raw = settings_path.read_text(encoding="utf-8").strip()
        if not raw:
            click.echo("Settings file is empty, nothing to remove.")
            return
        settings = json.loads(raw)
        if not isinstance(settings, dict):
            click.secho(f"Error reading {settings_path}", fg="red")
            return
    except (json.JSONDecodeError, OSError):
        click.secho(f"Error reading {settings_path}", fg="red")
        return

    changed = False

    raw_hooks = settings.get("hooks")
    hooks = raw_hooks if isinstance(raw_hooks, dict) else {}
    for event in list(hooks.keys()):
        entries = hooks[event]
        if not isinstance(entries, list):
            continue
        filtered = []
        for entry in entries:
            if not isinstance(entry, dict):
                filtered.append(entry)
                continue
            entry_hooks = entry.get("hooks", [])
            if not isinstance(entry_hooks, list):
                filtered.append(entry)
                continue
            kept = [
                h
                for h in entry_hooks
                if not (isinstance(h, dict) and _is_hebb_hook(str(h.get("command", ""))))
            ]
            if len(kept) != len(entry_hooks):
                changed = True
            if kept:
                entry["hooks"] = kept
                filtered.append(entry)
        if filtered:
            hooks[event] = filtered
        else:
            del hooks[event]
            changed = True

    if hooks:
        settings["hooks"] = hooks
    elif "hooks" in settings and isinstance(raw_hooks, dict):
        del settings["hooks"]
        changed = True

    # Remove MCP server
    raw_mcp = settings.get("mcpServers")
    mcp_servers = raw_mcp if isinstance(raw_mcp, dict) else {}
    if "hebb" in mcp_servers:
        del mcp_servers["hebb"]
        changed = True
    if mcp_servers:
        settings["mcpServers"] = mcp_servers
    elif "mcpServers" in settings and isinstance(raw_mcp, dict):
        del settings["mcpServers"]

    if changed:
        settings_path.write_text(json.dumps(settings, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        click.secho(f"Removed hebb from {settings_path}", fg="green")
    else:
        click.echo("hebb not found in settings, nothing to remove.")

    click.echo("Restart Claude Code to apply.")


def _remove_mcp_with_claude_cli(scope: str) -> None:
    if not shutil.which("claude"):
        return
    try:
        subprocess.run(
            ["claude", "mcp", "remove", "--scope", scope, "hebb"],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        pass

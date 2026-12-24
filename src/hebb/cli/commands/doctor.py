"""hebb doctor — diagnose local installation health."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import click
import httpx
from rich.console import Console
from rich.table import Table

from hebb.cli.commands.kb import probe_kb_status
from hebb.config.loader import find_config_file, load_settings
from hebb.config.settings import Settings
from hebb.embedding.local import is_model_cached
from hebb.retrieval.rerank.factory import resolve_rerank_provider
from hebb.retrieval.rerank.local import _is_cross_encoder_cached

console = Console()


@click.command("doctor")
def doctor_cmd() -> None:
    """Check local Hebb Mind setup and integration health."""
    table = Table(title="Hebb Mind Doctor")
    table.add_column("Check", style="cyan")
    table.add_column("Status")
    table.add_column("Details")

    _add_python_check(table)
    settings = _add_config_check(table)
    _add_static_check(table)
    if settings is not None:
        _add_model_check(table, settings)
        live_status = _add_service_check(table, settings)
        _add_rerank_check(table, settings, live_status)
    _add_kb_sidecar_check(table)
    _add_cli_check(table, "claude", ["claude", "mcp", "list"])
    _add_cli_check(table, "codex", ["codex", "mcp", "list"])

    console.print(table)


def _add_python_check(table: Table) -> None:
    version = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    ok = sys.version_info >= (3, 10)
    table.add_row("Python", _status(ok), version)


def _add_config_check(table: Table) -> Settings | None:
    config_path = find_config_file()
    if not config_path:
        table.add_row("Config", _status(False), "No hebb.json found. Run: hebb setup")
        return None

    settings = load_settings(config_path)
    table.add_row("Config", _status(True), str(config_path))
    table.add_row("Workspace", _status(settings.home_dir is not None), str(settings.home_dir))
    # Consolidation gates on llm_model (the actual driver of LLM calls), not
    # llm_api_key: a local/proxy model needs no key, while a set key without a
    # model still cannot consolidate.
    if not settings.llm_model:
        table.add_row("LLM", "[WARN]", "Not configured. Consolidation is disabled until llm_model is set.")
    else:
        table.add_row("LLM", "[OK]", settings.llm_model)
    return settings


def _add_static_check(table: Table) -> None:
    static_index = Path(__file__).resolve().parents[2] / "static" / "index.html"
    table.add_row("Web Console", _status(static_index.is_file()), str(static_index))


def _add_model_check(table: Table, settings: Settings) -> None:
    if not settings.embedding_enabled:
        table.add_row("Embedding", "[WARN]", "Disabled by config")
        return
    if settings.embedding_provider == "knowledge":
        detail = f"knowledge sidecar ({settings.embedding_model} dim={settings.embedding_dim} via {settings.akari_mem_url})"
        table.add_row("Embedding", "[OK]", detail)
        return
    if settings.embedding_provider == "api":
        detail = f"api ({settings.embedding_model} dim={settings.embedding_dim})"
        table.add_row("Embedding", "[OK]", detail)
        return
    cached = is_model_cached(settings.embedding_model)
    detail = f"{settings.embedding_model} dim={settings.embedding_dim}"
    if not cached:
        detail += ". Run: hebb model prefetch"
    table.add_row("Embedding", _status(cached), detail)


def _add_service_check(table: Table, settings: Settings) -> dict[str, object] | None:
    host = "127.0.0.1" if settings.host in ("0.0.0.0", "") else settings.host
    url = f"http://{host}:{settings.port}"
    try:
        health_resp = httpx.get(f"{url}/health", timeout=2)
        if getattr(health_resp, "status_code", 200) >= 400:
            raise RuntimeError(f"HTTP {health_resp.status_code}")
        table.add_row("Service", "[OK]", url)
        _add_service_manager_check(table, installed_expected=True)
        try:
            resp = httpx.get(f"{url}/status", timeout=2)
            if getattr(resp, "status_code", 200) >= 400:
                return None
            payload = resp.json()
            return payload if isinstance(payload, dict) else None
        except Exception:
            return None
    except Exception:
        table.add_row("Service", "[WARN]", f"Not running at {url}. Run: hebb service install")
        _add_service_manager_check(table, installed_expected=False)
        return None


def _add_rerank_check(
    table: Table,
    settings: Settings,
    live_status: dict[str, object] | None = None,
) -> None:
    """Report Hebb reranker health (live runtime status when running, else config/cache)."""
    if not settings.rerank_enabled:
        table.add_row("Reranker", "[WARN]", "Disabled by config")
        return

    rerank_info = live_status.get("rerank") if isinstance(live_status, dict) else None
    if isinstance(rerank_info, dict):
        provider = str(rerank_info.get("provider") or resolve_rerank_provider(settings))
        model = str(rerank_info.get("model") or settings.rerank_model)
        available = bool(rerank_info.get("available"))
        if available:
            detail = f"{provider} ({model})"
            if provider == "knowledge":
                detail += f" via {settings.akari_mem_url}"
            table.add_row("Reranker", "[OK]", detail)
        else:
            table.add_row("Reranker", "[WARN]", f"Degraded/unavailable at runtime ({provider}: {model})")
        return

    provider = resolve_rerank_provider(settings)
    if provider == "knowledge":
        table.add_row("Reranker", "[OK]", f"knowledge sidecar via {settings.akari_mem_url}")
        return
    if provider != "local":
        table.add_row("Reranker", "[WARN]", f"Unsupported rerank_provider={provider!r}")
        return
    cached = _is_cross_encoder_cached(settings.rerank_model)
    detail = f"local ({settings.rerank_model})"
    if not cached:
        detail += " — not cached locally"
    table.add_row("Reranker", _status(cached), detail)


def _add_service_manager_check(table: Table, *, installed_expected: bool) -> None:
    """Verify the OS service manager is registered, so the server survives reboot."""
    try:
        from hebb.utils.service_manager import UnsupportedPlatformError, get_manager

        manager = get_manager()
        status = manager.status()
    except UnsupportedPlatformError as exc:
        table.add_row("Auto-start", "[WARN]", str(exc))
        return
    except Exception as exc:  # pragma: no cover — defensive
        table.add_row("Auto-start", "[WARN]", f"Could not query service manager: {exc}")
        return

    label = manager.display_name
    if status.installed:
        if status.running:
            table.add_row("Auto-start", "[OK]", f"{label} (running)")
        else:
            table.add_row("Auto-start", "[WARN]", f"{label} installed but not running. Run: hebb service start")
    else:
        table.add_row("Auto-start", "[WARN]", f"{label}: not installed. Run: hebb service install")


def _add_kb_sidecar_check(table: Table) -> None:
    """Check Akari-Mem knowledge sidecar health and mode (read-only, never spawns)."""
    info = probe_kb_status(timeout=1.0)
    if info["running"]:
        memories = info["total"] if info["total"] is not None else "?"
        pending = info["pending"] if info["pending"] is not None else "?"
        detail = f"{info['url']} (mode={info['mode']}, device={info['device']}, memories={memories}, pending={pending})"
        table.add_row("Knowledge Sidecar", "[OK]", detail)
    else:
        detail = f"Not running at {info['url']} (mode={info['mode']}). Run: ahm kb start"
        table.add_row("Knowledge Sidecar", "[WARN]", detail)


def _add_cli_check(table: Table, name: str, command: list[str]) -> None:
    if not shutil.which(name):
        table.add_row(f"{name} MCP", "[WARN]", f"{name} CLI not found")
        return
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=5, check=False)
    except Exception as exc:
        table.add_row(f"{name} MCP", "[WARN]", str(exc))
        return
    status = "[OK]" if result.returncode == 0 and "hebb" in result.stdout else "[WARN]"
    install_cmd = "hebb claude-code install --scope user" if name == "claude" else "hebb codex install"
    detail = "hebb configured" if status == "[OK]" else f"Run: {install_cmd}"
    table.add_row(f"{name} MCP", status, detail)


def _status(ok: bool) -> str:
    return "[OK]" if ok else "[FAIL]"

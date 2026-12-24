"""hebb status — show service registration, server health, and scheduler jobs."""

from __future__ import annotations

import platform

import click
import httpx
from rich.console import Console
from rich.table import Table

from hebb.cli._url import resolve_server_url
from hebb.cli.commands.kb import probe_kb_status
from hebb.utils.service_manager import (
    UnsupportedPlatformError,
    get_manager,
)

console = Console()


@click.command("status")
@click.option("--url", default=None, help="Server URL (default: from config)")
def status_cmd(url: str | None) -> None:
    """Show service registration, server health, scheduler jobs, and KB sidecar."""
    _print_service_registration()

    if not url:
        url = resolve_server_url()

    hebb_ok = True
    health: dict[str, object] = {}
    status_data: dict[str, object] = {}
    try:
        health = httpx.get(f"{url}/health", timeout=5).json()
        status_data = httpx.get(f"{url}/status", timeout=5).json()
    except (httpx.ConnectError, httpx.RemoteProtocolError, httpx.ReadTimeout, httpx.ConnectTimeout):
        hebb_ok = False
        console.print(f"[red]Cannot connect to {url}[/]")
        console.print("  Install/start the background service: [cyan]hebb service install[/]")

    if hebb_ok:
        console.print(f"[green]Server is running[/] at {url} (v{health.get('version', '?')})")

        scheduler = status_data.get("scheduler", {})
        if isinstance(scheduler, dict) and scheduler.get("running"):
            table = Table(title="Scheduler Jobs")
            table.add_column("Job")
            table.add_column("Next Run")
            jobs = scheduler.get("jobs", {})
            if isinstance(jobs, dict):
                for job_id, info in jobs.items():
                    next_run = info.get("next_run_time", "N/A") if isinstance(info, dict) else "N/A"
                    table.add_row(str(job_id), str(next_run))
            console.print(table)
        else:
            console.print("[yellow]Scheduler is not running[/]")

    console.print()
    _print_kb_sidecar_status()

    if not hebb_ok:
        raise SystemExit(1)


def _print_kb_sidecar_status() -> None:
    """Print read-only Akari-Mem knowledge sidecar health and mode (never spawns)."""
    info = probe_kb_status(timeout=1.0)
    state_badge = "[green]running[/]" if info["running"] else "[yellow]stopped[/]"
    console.print("[bold]Knowledge Sidecar (Akari-Mem)[/]")
    console.print(f"  Status:    {state_badge}")
    console.print(f"  URL:       {info['url']}")
    console.print(f"  Mode:      {info['mode']}")
    console.print(f"  Device:    {info['device']}")
    console.print(f"  Embedding: {info['embedding']}")
    console.print(f"  Reranker:  {info['rerank']}")
    if info["running"]:
        console.print(f"  Memories:  {info['total'] if info['total'] is not None else 'N/A'}")
        console.print(f"  Pending:   {info['pending'] if info['pending'] is not None else 'N/A'}")
    else:
        console.print("  → Start with: [cmd]ahm kb start[/]")


def _print_service_registration() -> None:
    """Print the OS service-manager registration status (one section)."""
    try:
        manager = get_manager()
    except UnsupportedPlatformError as exc:
        console.print(f"[yellow]Service manager: {exc}[/]")
        return

    state = manager.status()
    console.print(f"[bold]{manager.display_name}[/] (OS: {platform.system()})")
    console.print(f"  Installed: {'[green]yes[/]' if state.installed else '[yellow]no[/]'}")
    if state.installed:
        console.print(f"  Running:   {'[green]yes[/]' if state.running else '[yellow]no[/]'}")
        if state.detail:
            console.print(f"  Detail:    {state.detail}")
        if manager.install_path:
            console.print(f"  Artifact:  [dim]{manager.install_path}[/]")
        if manager.logs_hint:
            console.print(f"  Logs:      [cmd]{manager.logs_hint}[/]")
    else:
        console.print("  → Install with: [cmd]hebb service install[/]")
    console.print()

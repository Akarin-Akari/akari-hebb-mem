"""ahm kb — manage the Akari-Mem knowledge-base sidecar daemon and store."""

from __future__ import annotations

import os
import time
from collections import deque
from pathlib import Path
from typing import Any

import click
from rich.console import Console

console = Console(soft_wrap=True)


def _detect_device(cfg: dict[str, Any], stats: dict[str, Any] | None = None) -> str:
    """Resolve the active or configured compute device without loading models."""
    if stats:
        reported = stats.get("device")
        if isinstance(reported, str) and reported.strip():
            return reported.strip()
        emb_label = str(stats.get("embedding", ""))
        if "ONNX" in emb_label:
            return "onnx-cpu"

    emb_cfg = cfg.get("embedding", {}) if isinstance(cfg, dict) else {}
    requested = str(emb_cfg.get("device") or os.environ.get("AKARI_DEVICE") or "auto").strip().lower()
    if requested and requested != "auto":
        return requested

    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def _make_readonly_client(cfg: dict[str, Any] | None = None) -> Any:
    """Construct a read-only ``DaemonClient`` with ``auto_spawn=False``."""
    from akari_mem import daemon_client
    from akari_mem.env_loader import DEFAULT_DAEMON_HOST, DEFAULT_DAEMON_PORT, resolve_config

    resolved = cfg if isinstance(cfg, dict) else resolve_config()
    daemon_cfg = resolved.get("daemon", {}) if isinstance(resolved, dict) else {}
    host = str(daemon_cfg.get("host", DEFAULT_DAEMON_HOST))
    port = int(daemon_cfg.get("port", DEFAULT_DAEMON_PORT))
    return daemon_client.DaemonClient(host=host, port=port, auto_spawn=False)


def _derive_mode(cfg: dict[str, Any], running: bool, stats: dict[str, Any] | None) -> str:
    """Summarize the sidecar's runtime search/model mode cleanly."""
    emb_mode = str((cfg.get("embedding") or {}).get("mode", "auto"))
    if not running:
        return f"stopped (configured: {emb_mode})"
    if not stats:
        return f"running ({emb_mode})"
    warmup = str(stats.get("warmup") or "").strip().lower()
    models_loaded = bool(stats.get("models_loaded"))
    if models_loaded and warmup in ("", "ready"):
        return "hybrid"
    if warmup and warmup not in ("ready",):
        return f"fts-only (warmup: {warmup})"
    return "hybrid" if models_loaded else "fts-only"


def probe_kb_status(*, timeout: float = 1.0) -> dict[str, Any]:
    """Read-only status check for the Akari-Mem sidecar (never auto-spawns).

    Args:
        timeout: Health-probe timeout in seconds.

    Returns:
        Dictionary with ``running``, ``url``, ``mode``, ``device``, ``embedding``,
        ``rerank``, ``total``, ``pending``, ``warmup``, ``models_loaded``, and
        ``data_dir``.
    """
    from akari_mem.env_loader import resolve_config

    cfg = resolve_config()
    client = _make_readonly_client(cfg)
    running = False
    stats: dict[str, Any] = {}
    try:
        running = bool(client.is_running(timeout=timeout))
        if running:
            raw_stats = client.get_stats()
            if isinstance(raw_stats, dict):
                stats = raw_stats
    except Exception:
        running = False
        stats = {}

    emb_cfg = cfg.get("embedding", {}) if isinstance(cfg, dict) else {}
    rnk_cfg = cfg.get("rerank", {}) if isinstance(cfg, dict) else {}
    embedding = str(stats.get("embedding") or emb_cfg.get("model") or "default")
    rerank = str(stats.get("rerank") or rnk_cfg.get("model") or "none")
    total_val = stats.get("total")
    pending_val = stats.get("index_queue_size")
    return {
        "running": running,
        "url": str(client.base_url),
        "mode": _derive_mode(cfg, running, stats),
        "device": _detect_device(cfg, stats if running else None),
        "embedding": embedding,
        "rerank": rerank,
        "total": int(total_val) if isinstance(total_val, int) else None,
        "pending": int(pending_val) if isinstance(pending_val, int) else None,
        "warmup": stats.get("warmup") if running else None,
        "models_loaded": bool(stats.get("models_loaded")) if running else False,
        "data_dir": str(cfg.get("data_dir", "")),
    }


def start_kb_sidecar() -> dict[str, Any]:
    """Start the Akari-Mem sidecar daemon via ``akari_mem.daemon_client.get_client``.

    Returns:
        Status summary dictionary with URL, device, and model details.

    Raises:
        click.ClickException: If the sidecar fails to become ready.
    """
    from akari_mem import daemon_client
    from akari_mem.env_loader import DEFAULT_DAEMON_HOST, DEFAULT_DAEMON_PORT, resolve_config

    cfg = resolve_config()
    daemon_cfg = cfg.get("daemon", {}) if isinstance(cfg, dict) else {}
    expected_host = str(daemon_cfg.get("host", DEFAULT_DAEMON_HOST))
    expected_port = int(daemon_cfg.get("port", DEFAULT_DAEMON_PORT))

    # Avoid reusing a stale module-level singleton if AKARI_MEM_PORT / config changed.
    cached = getattr(daemon_client, "_client", None)
    if cached is not None and (cached.host != expected_host or int(cached.port) != expected_port):
        daemon_client._client = None

    client = daemon_client.get_client()
    ready = bool(client.ensure_running(auto_spawn=True))
    if not ready:
        raise click.ClickException(f"Akari-Mem sidecar failed to start at {client.base_url}")

    stats: dict[str, Any] = {}
    try:
        raw_stats = client.get_stats()
        if isinstance(raw_stats, dict):
            stats = raw_stats
    except Exception:
        stats = {}

    emb_cfg = cfg.get("embedding", {}) if isinstance(cfg, dict) else {}
    rnk_cfg = cfg.get("rerank", {}) if isinstance(cfg, dict) else {}
    return {
        "running": True,
        "url": str(client.base_url),
        "mode": _derive_mode(cfg, True, stats),
        "device": _detect_device(cfg, stats),
        "embedding": str(stats.get("embedding") or emb_cfg.get("model") or "default"),
        "rerank": str(stats.get("rerank") or rnk_cfg.get("model") or "none"),
        "total": stats.get("total"),
        "pending": stats.get("index_queue_size"),
        "warmup": stats.get("warmup"),
    }


def stop_kb_sidecar(*, wait_seconds: float = 5.0) -> tuple[bool, str]:
    """Stop the Akari-Mem sidecar daemon cleanly without auto-spawning.

    Args:
        wait_seconds: Maximum seconds to wait for shutdown confirmation.

    Returns:
        ``(was_running, base_url)`` tuple.

    Raises:
        click.ClickException: If the sidecar daemon is still running after
            the shutdown request and wait window expire.
    """
    import urllib.error

    from akari_mem.daemon_client import DaemonError

    client = _make_readonly_client()
    url = str(client.base_url)
    if not client.is_running():
        return False, url

    shutdown_error: DaemonError | None = None
    http_rejected = False
    try:
        client.shutdown()
    except DaemonError as exc:
        # Connection may close immediately as the daemon shuts down; record
        # the error and verify below whether the daemon actually stopped.
        shutdown_error = exc
        http_rejected = isinstance(exc.__cause__, urllib.error.HTTPError) or str(exc).startswith("HTTP ")

    if http_rejected:
        if not client.is_running(timeout=0.5):
            return True, url
        raise click.ClickException(f"Akari-Mem sidecar at {url} rejected shutdown: {shutdown_error}") from shutdown_error

    deadline = time.monotonic() + wait_seconds
    while True:
        if not client.is_running(timeout=0.5):
            return True, url
        if time.monotonic() >= deadline:
            break
        time.sleep(0.1)

    if client.is_running(timeout=0.5):
        detail = f": {shutdown_error}" if shutdown_error is not None else ""
        raise click.ClickException(
            f"Akari-Mem sidecar at {url} did not stop within {wait_seconds:.1f}s{detail}"
        ) from shutdown_error
    return True, url


def _require_daemon_stopped(action: str) -> dict[str, Any]:
    """Ensure the sidecar daemon is NOT running before offline store operations.

    Args:
        action: Human-readable action name for the error message.

    Returns:
        Resolved akari-mem configuration dictionary.

    Raises:
        click.ClickException: If the sidecar daemon is currently running.
    """
    from akari_mem.env_loader import resolve_config

    cfg = resolve_config()
    client = _make_readonly_client(cfg)
    if client.is_running():
        raise click.ClickException(
            f"Cannot run '{action}' while the Akari-Mem sidecar daemon is running ({client.base_url}). "
            "Stop it first with: ahm kb stop"
        )
    return cfg


def _tail_file(path: Path, lines: int) -> str:
    """Return the last *lines* lines of *path*."""
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        tail = deque(handle, maxlen=max(lines, 1))
    return "".join(tail)


@click.group("kb")
def kb_cmd() -> None:
    """Manage the Akari-Mem knowledge-base sidecar daemon and store."""


@kb_cmd.command("start")
def kb_start() -> None:
    """Start the Akari-Mem knowledge-base sidecar daemon."""
    info = start_kb_sidecar()
    console.print(f"[green]Akari-Mem sidecar is running[/] at {info['url']}")
    console.print(f"  Device:    {info['device']}")
    console.print(f"  Embedding: {info['embedding']}")
    console.print(f"  Reranker:  {info['rerank']}")
    if info.get("warmup"):
        console.print(f"  Warmup:    {info['warmup']}")


@kb_cmd.command("stop")
def kb_stop() -> None:
    """Stop the Akari-Mem knowledge-base sidecar daemon."""
    was_running, url = stop_kb_sidecar()
    if not was_running:
        console.print(f"[yellow]Akari-Mem sidecar is not running[/] ({url}).")
        return
    console.print(f"[green]Akari-Mem sidecar stopped[/] ({url}).")


@kb_cmd.command("status")
def kb_status() -> None:
    """Show read-only status of the Akari-Mem sidecar (never auto-spawns)."""
    info = probe_kb_status()
    state_badge = "[green]running[/]" if info["running"] else "[yellow]stopped[/]"
    console.print("[bold]Akari-Mem Knowledge Sidecar[/]")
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
        console.print("  Memories:  N/A (sidecar stopped)")
        console.print("  Pending:   N/A (sidecar stopped)")


@kb_cmd.command("logs")
@click.option("--warmup", is_flag=True, default=False, help="Show warmup.log instead of daemon-stderr.log.")
@click.option("--lines", "-n", type=int, default=50, show_default=True, help="Number of trailing lines to show.")
def kb_logs(warmup: bool, lines: int) -> None:
    """Show trailing lines of the Akari-Mem sidecar log."""
    from akari_mem.env_loader import resolve_config

    cfg = resolve_config()
    data_dir = Path(str(cfg["data_dir"]))
    filename = "warmup.log" if warmup else "daemon-stderr.log"
    log_path = data_dir / filename
    if not log_path.is_file():
        console.print(f"[yellow]Log file not found:[/] {log_path}")
        return
    output = _tail_file(log_path, lines)
    click.echo(output, nl=False if output.endswith("\n") else True)


@kb_cmd.command("backup")
@click.option(
    "--output",
    "-o",
    type=click.Path(file_okay=False, dir_okay=True, path_type=Path),
    default=None,
    help="Target backup directory (default: <kb_home>/backups).",
)
def kb_backup(output: Path | None) -> None:
    """Create and verify a hot SQLite backup of the Akari-Mem database."""
    from akari_mem import backup as backup_mod
    from akari_mem.env_loader import get_kb_home, resolve_config

    cfg = resolve_config()
    db_path = Path(str(cfg["data_dir"])) / "akari-mem.db"
    if not db_path.is_file():
        raise click.ClickException(f"Akari-Mem database not found: {db_path}")

    try:
        backup_dir = output.expanduser().resolve() if output is not None else (get_kb_home() / "backups")
        manifest = backup_mod.create_backup(db_path=db_path, backup_dir=backup_dir)
    except backup_mod.SnapshotError as exc:
        raise click.ClickException(f"Backup failed ({exc.code}): {exc.message}") from exc
    except OSError as exc:
        raise click.ClickException(f"Backup failed: {exc}") from exc

    manifest_path = manifest.get("manifest_path")
    if not manifest_path or not backup_mod.verify_backup(manifest_path):
        raise click.ClickException(f"Backup verification failed for {manifest_path or backup_dir}")

    console.print("[green]Backup verified[/]")
    console.print(f"  Snapshot: {manifest['snapshot_path']}")
    console.print(f"  Manifest: {manifest_path}")
    console.print(f"  Memories: {manifest.get('memory_count', 0)}")
    console.print(f"  SHA-256:  {manifest.get('sha256', '')}")


@kb_cmd.command("migrate")
@click.option(
    "--source",
    type=str,
    default=None,
    help="Path to source claude-mem.db (default: ~/.claude-mem/claude-mem.db).",
)
def kb_migrate(source: str | None) -> None:
    """Import observations from claude-mem into Akari-Mem (requires sidecar stopped)."""
    cfg = _require_daemon_stopped("migrate")
    from akari_mem import migrate as migrate_mod
    from akari_mem.embeddings import create_provider
    from akari_mem.store import MemoryStore

    provider = create_provider(cfg.get("embedding", {}))
    store = MemoryStore(data_dir=str(cfg["data_dir"]), embedding_provider=provider)
    source_path = source if source is not None else migrate_mod.CLAUDE_MEM_DB
    migrate_mod.migrate_from_claude_mem(store, db_path=source_path)
    console.print("[green]Akari-Mem migration complete.[/]")


@kb_cmd.command("rebuild")
def kb_rebuild() -> None:
    """Rebuild ChromaDB vector index from SQLite memories (requires sidecar stopped)."""
    cfg = _require_daemon_stopped("rebuild")
    from akari_mem.embeddings import create_provider
    from akari_mem.store import MemoryStore

    provider = create_provider(cfg.get("embedding", {}))
    store = MemoryStore(data_dir=str(cfg["data_dir"]), embedding_provider=provider)
    store.rebuild_vectors()
    console.print("[green]Akari-Mem vector index rebuilt.[/]")


@kb_cmd.command("rebuild-fts")
def kb_rebuild_fts() -> None:
    """Rebuild SQLite FTS5 index with jieba tokenization (requires sidecar stopped)."""
    cfg = _require_daemon_stopped("rebuild-fts")
    from akari_mem.embeddings import create_provider
    from akari_mem.store import MemoryStore

    provider = create_provider(cfg.get("embedding", {}))
    store = MemoryStore(data_dir=str(cfg["data_dir"]), embedding_provider=provider)
    store.rebuild_fts()
    console.print("[green]Akari-Mem FTS5 index rebuilt.[/]")

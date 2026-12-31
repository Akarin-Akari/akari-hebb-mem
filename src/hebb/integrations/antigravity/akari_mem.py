"""Thin read-only federated search adapter for ``akari_mem``.

Delegates directly to :mod:`hebb.retrieval.federated` (direct ``GET /deep`` with
read-only local SQLite FTS5 fallback).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from hebb.config.settings import Settings
from hebb.config.workspace import resolve_workspace
from hebb.retrieval.federated import (
    excluded_knowledge_projects,
    normalize_akari_record,
    search_knowledge_sidecar,
)

__all__ = ["normalize_akari_record", "search_akari_mem"]


def _resolve_adapter_settings() -> tuple[bool, Settings]:
    """Resolve enablement flag and ``Settings`` for Antigravity sidecar recall."""
    enabled = os.environ.get("HEBB_AKARI_MEM_ENABLED", "1").strip().lower() not in {"0", "false", "no"}
    workspace = resolve_workspace()
    cfg_path = workspace / "hebb.json"

    settings = Settings(home_dir=workspace)
    if cfg_path.is_file():
        try:
            raw = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                if "akari_mem_enabled" in raw:
                    enabled = bool(raw["akari_mem_enabled"])
                values = {k: v for k, v in raw.items() if k in Settings.model_fields and k != "home_dir"}
                if "engineering_mode" not in values and (
                    "engineering_project" in values or "engineering_allowlist" in values
                ):
                    values["engineering_mode"] = "allowlist"
                settings = Settings(home_dir=workspace, **values)
        except (OSError, ValueError):
            settings = Settings(home_dir=workspace)

    updates: dict[str, Any] = {}
    env_url = os.environ.get("AKARI_MEM_URL", "").strip()
    if env_url:
        updates["akari_mem_url"] = env_url
    env_db = os.environ.get("AKARI_MEM_DB_PATH", "").strip()
    if env_db:
        updates["akari_mem_db_path"] = env_db
    if updates:
        settings = settings.model_copy(update=updates)

    return enabled, settings


def search_akari_mem(
    query: str,
    *,
    limit: int = 3,
    http_timeout: float = 8.0,
    hebb_url: str | None = None,
    cwd: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Query the ``akari_mem`` knowledge sidecar directly with SQLite FTS5 fallback.

    Args:
        query: Search query string.
        limit: Maximum number of normalized candidates to return.
        http_timeout: Timeout in seconds for sidecar HTTP requests.
        hebb_url: Deprecated compatibility parameter (ignored; no embed loopback).
        cwd: Optional working directory for engineering denylist resolution.

    Returns:
        Normalized Hebb candidate dictionaries.
    """
    del hebb_url  # Unused: direct sidecar /deep replaces legacy embed loopback.
    if not query.strip():
        return []
    enabled, settings = _resolve_adapter_settings()
    if not enabled:
        return []

    exclude = excluded_knowledge_projects(settings, cwd=cwd)
    return search_knowledge_sidecar(
        query,
        settings=settings,
        limit=limit,
        exclude_projects=exclude,
        timeout=http_timeout,
    )

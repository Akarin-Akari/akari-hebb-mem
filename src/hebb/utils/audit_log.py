"""Structured JSONL audit logging for search tuning and Antigravity hook diagnostics."""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from hebb.config.workspace import resolve_workspace

logger = logging.getLogger(__name__)

_MAX_LOG_BYTES = 5 * 1024 * 1024
_TITLE_PREVIEW_LEN = 80


def audit_log_path(home: Path | None = None) -> Path:
    """Return the active workspace audit log file path (``<home>/logs/search_audit.jsonl``).

    Args:
        home: Optional workspace home directory. Defaults to :func:`resolve_workspace`.

    Returns:
        Path to ``search_audit.jsonl``.
    """
    base = Path(home) if home is not None else resolve_workspace()
    return base / "logs" / "search_audit.jsonl"


def _safe_round_score(val: Any) -> float:
    try:
        return round(float(val or 0), 4)
    except (TypeError, ValueError):
        return 0.0


def summarize_hits(results: Sequence[Any], limit: int = 5) -> list[dict[str, Any]]:
    """Extract compact diagnostic fields from search results (Pydantic models or REST dicts)."""
    out: list[dict[str, Any]] = []
    for item in results[:limit]:
        if isinstance(item, dict):
            raw_mem = item.get("memory")
            mem = raw_mem if isinstance(raw_mem, dict) else {}
            content = str(mem.get("content") or "")
            first_line = content.splitlines()[0][:_TITLE_PREVIEW_LEN] if content else ""
            out.append(
                {
                    "id": mem.get("id", ""),
                    "partition": mem.get("partition_id", ""),
                    "score": _safe_round_score(item.get("score", 0)),
                    "raw_rel": _safe_round_score(item.get("relevance_score", 0)),
                    "title": first_line,
                }
            )
        else:
            mem_obj = getattr(item, "memory", None)
            content = str(getattr(mem_obj, "content", "") or "")
            first_line = content.splitlines()[0][:_TITLE_PREVIEW_LEN] if content else ""
            out.append(
                {
                    "id": getattr(mem_obj, "id", ""),
                    "partition": getattr(mem_obj, "partition_id", ""),
                    "score": _safe_round_score(getattr(item, "score", 0)),
                    "raw_rel": _safe_round_score(getattr(item, "relevance_score", 0)),
                    "title": first_line,
                }
            )
    return out


def write_audit_event(
    event: str,
    payload: dict[str, Any],
    *,
    home: Path | None = None,
) -> None:
    """Append a single JSONL audit record; fails open so logging never disrupts callers.

    Writes ``{"ts": <UTC ISO>, "event": event, "pid": <pid>, "payload": payload}``
    to ``<home>/logs/search_audit.jsonl``. Rotates single-generation to
    ``search_audit.jsonl.1`` when the active file exceeds 5 MiB.

    Args:
        event: Event name (e.g. ``search``, ``pre_invocation``, ``session_start``,
            ``stop``, ``skipped_current_session_dominant``).
        payload: Structured event payload dictionary.
        home: Optional workspace home directory override.
    """
    try:
        path = audit_log_path(home=home)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.is_file() and path.stat().st_size > _MAX_LOG_BYTES:
            rotated = path.with_suffix(".jsonl.1")
            if rotated.exists():
                rotated.unlink()
            path.rename(rotated)

        record = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
            "event": event,
            "pid": os.getpid(),
            "payload": payload,
        }
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception:
        logger.debug("Audit log write failed", exc_info=True)

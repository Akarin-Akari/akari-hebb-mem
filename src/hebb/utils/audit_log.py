"""Structured JSONL audit logging for search tuning and Antigravity hook diagnostics."""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from hebb.config.workspace import resolve_workspace

logger = logging.getLogger(__name__)

_MAX_LOG_BYTES = 5 * 1024 * 1024
_TITLE_PREVIEW_LEN = 80


def audit_log_path() -> Path:
    """Return the active workspace audit log file path (``<HEBB_HOME>/logs/search_audit.jsonl``)."""
    return resolve_workspace() / "logs" / "search_audit.jsonl"


def summarize_hits(results: Sequence[Any], limit: int = 5) -> list[dict[str, Any]]:
    """Extract compact diagnostic fields from search results (Pydantic models or REST dicts)."""
    out: list[dict[str, Any]] = []
    for item in results[:limit]:
        if isinstance(item, dict):
            mem = item.get("memory") or {}
            content = str(mem.get("content") or "")
            first_line = content.splitlines()[0][:_TITLE_PREVIEW_LEN] if content else ""
            out.append(
                {
                    "id": mem.get("id", ""),
                    "partition": mem.get("partition_id", ""),
                    "score": round(float(item.get("score", 0) or 0), 4),
                    "raw_rel": round(float(item.get("relevance_score", 0) or 0), 4),
                    "title": first_line,
                }
            )
        else:
            mem = getattr(item, "memory", None)
            content = str(getattr(mem, "content", "") or "")
            first_line = content.splitlines()[0][:_TITLE_PREVIEW_LEN] if content else ""
            out.append(
                {
                    "id": getattr(mem, "id", ""),
                    "partition": getattr(mem, "partition_id", ""),
                    "score": round(float(getattr(item, "score", 0) or 0), 4),
                    "raw_rel": round(float(getattr(item, "relevance_score", 0) or 0), 4),
                    "title": first_line,
                }
            )
    return out


def write_audit_event(event: str, payload: dict[str, Any]) -> None:
    """Append a single JSONL audit record; fails open so logging never disrupts requests."""
    try:
        path = audit_log_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.is_file() and path.stat().st_size > _MAX_LOG_BYTES:
            rotated = path.with_suffix(".jsonl.1")
            if rotated.exists():
                rotated.unlink()
            path.rename(rotated)

        record = {
            "ts": datetime.now().astimezone().isoformat(timespec="seconds"),
            "event": event,
            **payload,
        }
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception:
        logger.debug("Audit log write failed", exc_info=True)

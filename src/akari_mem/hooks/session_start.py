"""
akari-mem SessionStart hook for Claude Code.

Called by Claude Code's SessionStart hook to auto-inject recent memories.
Reads SQLite directly in read-only mode (mode=ro, uri=True) with zero daemon
spawn and zero model loading. Outputs to stderr which Claude Code reads.
"""

from __future__ import annotations

import os
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from typing import Any

# Ensure package parent directory (`src/`) is importable when invoked as a script
_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_src_root = os.path.dirname(_project_root)
if _src_root not in sys.path:
    sys.path.insert(0, _src_root)

from akari_mem.env_loader import resolve_config, setup  # noqa: E402


def load_recent_memories(limit: int = 10, db_path: str | Path | None = None) -> list[dict[str, Any]]:
    """Read the most recent memories directly from SQLite in strict read-only mode."""
    target = Path(db_path) if db_path is not None else Path(resolve_config()["data_dir"]) / "akari-mem.db"
    if not target.is_file():
        return []
    uri = f"{target.resolve().as_uri()}?mode=ro"
    with closing(sqlite3.connect(uri, uri=True, timeout=2.0)) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT id, title, tags, project, created_at FROM memories ORDER BY id DESC LIMIT ?",
            (int(limit),),
        ).fetchall()
        return [dict(row) for row in rows]


def main(limit: int = 10) -> int:
    """Entry point for the SessionStart hook. Prints recent memories to stderr."""
    setup()
    try:
        recent = load_recent_memories(limit=limit)
        if recent:
            lines = [
                "[akari-mem] Auto-loaded recent memories:",
                "",
            ]
            for m in recent:
                tags = (m.get("tags") or "")[:30]
                title = (m.get("title") or "")[:60]
                lines.append(f"  #{m['id']} {title}  [{tags}]")
            lines.append("")
            lines.append(f"[akari-mem] Total: {len(recent)} recent | Use search_memory for semantic search")
            lines.append("")
            for line in lines:
                print(line, file=sys.stderr)
    except Exception as e:
        print(f"[akari-mem] Hook error: {e}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

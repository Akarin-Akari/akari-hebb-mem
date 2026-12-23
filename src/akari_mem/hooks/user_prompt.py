"""
akari-mem UserPromptSubmit hook for Claude Code.

Called on every user message. Performs lightweight FTS5 keyword search
in strict read-only mode (mode=ro, uri=True) and outputs matching memories
to stderr for Claude to use as context.

No model loading — pure SQLite FTS5 for instant results.
"""

from __future__ import annotations

import json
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


def _quote_fts_term(term: str) -> str:
    return '"' + term.replace('"', '""') + '"'


def search_related_memories(
    user_query: str,
    limit: int = 5,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Run read-only FTS5 keyword lookup for a user prompt."""
    if not user_query or len(user_query) < 5:
        return []

    target = Path(db_path) if db_path is not None else Path(resolve_config()["data_dir"]) / "akari-mem.db"
    if not target.is_file():
        return []

    # Extract keywords (split by space, take meaningful words)
    words = [w.strip() for w in user_query.split() if len(w.strip()) >= 2]
    if not words:
        return []

    # Tokenize with jieba for CJK support
    try:
        from akari_mem.tokenizer import tokenize_query

        fts_query = tokenize_query(" ".join(words[:5]))
        # Wrap each jieba token as OR term for better recall
        tokens = [t.strip() for t in fts_query.split() if t.strip()]
        if tokens:
            fts_query = " OR ".join(_quote_fts_term(t) for t in tokens)
        else:
            fts_query = " OR ".join(_quote_fts_term(w) for w in words[:5])
    except ImportError:
        # Fallback: use raw words if tokenizer unavailable
        fts_query = " OR ".join(_quote_fts_term(w) for w in words[:5])

    uri = f"{target.resolve().as_uri()}?mode=ro"
    with closing(sqlite3.connect(uri, uri=True, timeout=2.0)) as db:
        db.row_factory = sqlite3.Row
        try:
            rows = db.execute(
                "SELECT m.id, m.title, m.tags FROM memories m "
                "JOIN memories_fts f ON m.id = f.rowid "
                "WHERE memories_fts MATCH ? "
                "ORDER BY rank LIMIT ?",
                (fts_query, int(limit)),
            ).fetchall()
            return [dict(r) for r in rows]
        except Exception:
            return []


def main(raw_input: str | None = None) -> int:
    """Entry point for the UserPromptSubmit hook. Prints matches to stderr."""
    setup()
    try:
        raw = sys.stdin.read() if raw_input is None else raw_input
        hook_input = json.loads(raw) if raw.strip() else {}
        user_query = hook_input.get("user_prompt", "") if isinstance(hook_input, dict) else ""
        if not isinstance(user_query, str) or len(user_query) < 5:
            return 0

        rows = search_related_memories(user_query)
        if rows:
            print(f"[akari-mem] Found {len(rows)} related memories:", file=sys.stderr)
            for r in rows:
                print(f"  #{r['id']} {(r.get('title') or '')[:60]}", file=sys.stderr)
            print(
                "[akari-mem] Use search_memory tool for full semantic search.",
                file=sys.stderr,
            )
    except Exception as e:
        print(f"[akari-mem] Hook error: {e}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

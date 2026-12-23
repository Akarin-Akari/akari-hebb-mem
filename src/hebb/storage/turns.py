"""Retain only turn identities after short-term memory consolidation."""

from __future__ import annotations

from hebb.models.memory import MemoryCreate

_HOSTS = {
    "hook:stop": "claude_code",
    "hook:codex-stop": "codex",
    "hook:antigravity-stop": "antigravity",
    "sync:claude_code": "claude_code",
    "sync:codex": "codex",
}


def turn_receipt(data: MemoryCreate) -> tuple[str, str, int] | None:
    """Extract ``(host, session_id, turn)`` for a hippocampus turn memory.

    Args:
        data: Incoming memory creation payload.

    Returns:
        A ``(host, session_id, turn)`` tuple when ``data`` targets
        ``mem_hippocampus`` with a recognized host source and turn metadata,
        otherwise ``None``.
    """
    host = _HOSTS.get(data.source or "")
    meta = data.metadata
    if data.partition_id == "mem_hippocampus" and host and meta.session_id and meta.turn is not None:
        return host, meta.session_id, meta.turn
    return None

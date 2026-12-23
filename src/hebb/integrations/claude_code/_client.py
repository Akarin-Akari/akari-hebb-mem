"""Shared HTTP client and stdin helpers for Claude Code hooks."""

from __future__ import annotations

import hashlib
import json
import logging
import sys
from typing import Any, cast

import httpx

from hebb.utils.service import ensure_service_running, is_server_running, resolve_base_url

logger = logging.getLogger(__name__)

# Hooks with tight budgets (e.g. UserPromptSubmit's 5s Claude Code hook timeout)
# must fail fast via a short /health probe instead of blocking up to 15s on
# OS service auto-start.
_FAST_PROBE_ONLY_MAX_TIMEOUT = 5.0
_FAST_PROBE_TIMEOUT = 0.5


def read_hook_input() -> dict[str, Any]:
    """Parse JSON from stdin provided by Claude Code hooks.

    Returns an empty dict on EOF, empty stdin, or malformed JSON.
    """
    try:
        data = sys.stdin.read()
        if not data.strip():
            return {}
        return cast("dict[str, Any]", json.loads(data))
    except (json.JSONDecodeError, OSError):
        return {}


def resolve_session_id(hook_input: dict[str, Any]) -> str:
    """Return a stable session identifier for write/recall correlation.

    Prefers ``hook_input.session_id`` (Claude Code provides this for every
    hook event). When absent — e.g. a custom invocation that only carries
    ``transcript_path`` — derives a deterministic ID from the transcript
    path so the same session always hashes to the same value, which keeps
    the recall-time "filter out my own session" check working.

    Returns ``""`` when neither field is available; callers should treat
    that as "do not filter".
    """
    sid = hook_input.get("session_id", "") or ""
    if sid:
        return sid
    transcript_path = hook_input.get("transcript_path", "") or ""
    if transcript_path:
        return hashlib.sha256(transcript_path.encode()).hexdigest()[:16]
    return ""


def get_client(timeout: float = 10, *, auto_start: bool | None = None) -> httpx.Client:
    """Return a synchronous HTTP client pointing at the Hebb Mind REST API.

    For latency-sensitive hooks (``auto_start=False``, or ``auto_start=None``
    with ``timeout <= 5.0``), checks ``/health`` with a fast probe and raises
    :class:`httpx.ConnectError` when unreachable instead of blocking up to 15s
    on service auto-start. For auto-start-eligible hooks (SessionStart / Stop,
    or explicit ``auto_start=True``), bounds auto-start wait to fit within
    ``timeout`` even when a user-configured ``federated_timeout_seconds`` cap
    shrinks ``timeout`` below 5s.

    Args:
        timeout: Per-request HTTP timeout in seconds.
        auto_start: Explicit override for OS service auto-start eligibility.
            ``None`` preserves the default ``timeout > 5.0`` heuristic.

    Returns:
        Configured synchronous :class:`httpx.Client`.

    Raises:
        httpx.ConnectError: If the Hebb Mind daemon is unreachable within the
            hook's startup budget.
    """
    url = resolve_base_url()
    should_auto_start = timeout > _FAST_PROBE_ONLY_MAX_TIMEOUT if auto_start is None else auto_start
    if not should_auto_start:
        probe_timeout = min(_FAST_PROBE_TIMEOUT, max(0.05, float(timeout)))
        if not is_server_running(url, timeout=probe_timeout):
            raise httpx.ConnectError(f"Hebb Mind service unreachable at {url}")
        return httpx.Client(base_url=url, timeout=timeout)

    wait_seconds = min(15.0, max(0.0, float(timeout) * 0.5))
    probe_timeout = min(1.0, max(0.2, float(timeout) * 0.1))
    if not ensure_service_running(wait_seconds=wait_seconds, probe_timeout=probe_timeout):
        raise httpx.ConnectError(f"Hebb Mind service unreachable at {url}")
    return httpx.Client(base_url=url, timeout=timeout)

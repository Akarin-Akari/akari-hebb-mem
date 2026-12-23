"""SessionStart and UserPromptSubmit hooks — recall cross-session memories."""

from __future__ import annotations

import json
import logging
import os
import re
import sys
from typing import Any

import httpx

from hebb.config.settings import Settings
from hebb.config.workspace import resolve_workspace
from hebb.ingest.noise import is_greeting_only, strip_noise
from hebb.integrations.claude_code._client import (
    get_client,
    read_hook_input,
    resolve_session_id,
)
from hebb.integrations.engineering import scope
from hebb.retrieval.federated import federated_recall, merge_federated_candidates
from hebb.utils.audit_log import summarize_hits, write_audit_event

logger = logging.getLogger(__name__)

_TOP_K_FETCH = 20
_TOP_K_RETURN = 10
_KB_TOP_K = 5
_PER_SOURCE_QUOTA = 2
# Cap on the adaptive over-fetch: if a long active session drowns out the
# initial fetch, re-issue the search with a larger ``top_k`` until enough
# cross-session results survive the filter or this ceiling is reached. Bounded
# so a pathological session can never trigger an unbounded fetch loop.
_TOP_K_FETCH_MAX = 100
_PROMPT_MIN_LEN = 4
_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")
_SESSION_START_QUERY = "recent context and user preferences"
# Minimum score advantage required for a current-session top hit to suppress
# weaker cross-session injection (prevents echoing freshly written turns while
# still allowing equally high-scoring cross-session memories through).
_DOMINANT_SCORE_GAP = 0.15
# Per-memory character cap when injecting into Claude Code / Codex hooks —
# aligned with the Antigravity pipeline (2500 chars) so consolidated memories
# render intact while bounding extreme raw turns.
_MAX_INJECT_CHARS = 2500


def _is_recall_worthy(prompt: str) -> bool:
    """Activation judgment for the UserPromptSubmit / PreInvocation recall hook.

    This is deliberately distinct from the storage judgment in
    ``transcript._is_storable_user_text``: the two hooks ask different
    questions of the same utterance. Recall only fires for a prompt that
    carries a genuine information need — long enough to be a question and
    not a pure greeting / acknowledgement. Those greetings are still kept
    by the storage path as collected feedback; here they simply earn no
    recall.

    Any prompt containing at least one CJK character (that is not a pure
    greeting/continuation word) is eligible for recall, because a single
    Chinese word or name ("乐宜收") already carries high semantic density.
    Pure ASCII/English prompts still require ``_PROMPT_MIN_LEN`` characters.
    """
    if not prompt or is_greeting_only(prompt):
        return False
    if _CJK_CHAR_RE.search(prompt):
        return True
    return len(prompt) >= _PROMPT_MIN_LEN


def handle() -> None:
    """SessionStart: warm up with a generic background recall."""
    hook_input = read_hook_input()
    session_id = resolve_session_id(hook_input)
    _recall_and_print(
        query=_SESSION_START_QUERY,
        current_session_id=session_id,
        timeout=20,
        cwd=hook_input.get("cwd"),
        event_name="session_start",
    )


def handle_prompt() -> None:
    """UserPromptSubmit: recall memories relevant to *this* prompt.

    The user's prompt — stripped of system-reminder noise — is the search
    query. Memories from the current session are excluded so the model
    doesn't re-read what's already in its context.

    A pure greeting / acknowledgement ("hi", "thanks", "好的") carries no
    query intent, so it does not trigger a recall. This is independent of
    the storage judgment in ``transcript._is_storable_user_text`` — those
    same utterances are still *stored* there as collected feedback.
    """
    hook_input = read_hook_input()
    session_id = resolve_session_id(hook_input)
    prompt = strip_noise(hook_input.get("prompt", ""))
    if not _is_recall_worthy(prompt):
        return
    _recall_and_print(
        query=prompt,
        current_session_id=session_id,
        timeout=5,
        cwd=hook_input.get("cwd"),
        event_name="pre_invocation",
    )


def _top_score(results: list[dict[str, Any]]) -> float:
    """Return the numeric top-1 score from a result list, or 0.0 when empty."""
    if not results:
        return 0.0
    return round(float(results[0].get("score", 0) or 0), 4)


def _skip_current_session_dominant(
    raw: list[dict[str, Any]],
    cross: list[dict[str, Any]],
    current_session_id: str,
) -> bool:
    """Return True when raw top hits are dominated by the current session.

    When the user is continuing a topic already saturated in the active session
    and cross-session hits score noticeably lower, injecting those weaker
    memories adds noise rather than value. Equally high-scoring cross-session
    hits (e.g. surfaced via adaptive over-fetch) are NOT skipped.

    Args:
        raw: Full unfiltered search results (highest score first).
        cross: Filtered cross-session results (current session excluded).
        current_session_id: Active session identifier; ``""`` disables the check.

    Returns:
        ``True`` if cross-session injection should be skipped.
    """
    if not current_session_id or not raw or not cross:
        return False

    if not _is_current_session(raw[0], current_session_id):
        return False

    raw_top = _top_score(raw)
    cross_top = _top_score(cross)
    return (raw_top - cross_top) >= _DOMINANT_SCORE_GAP


def _load_federated_settings() -> tuple[bool, Settings]:
    """Resolve sidecar enablement and ``Settings`` for hook-time federated recall."""
    enabled = os.environ.get("HEBB_AKARI_MEM_ENABLED", "1").strip().lower() not in {"0", "false", "no"}
    try:
        workspace = resolve_workspace()
    except OSError:
        workspace = None

    settings = Settings(home_dir=workspace)
    if workspace is not None:
        cfg_path = workspace / "hebb.json"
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


def _recall_and_print(
    query: str,
    current_session_id: str,
    timeout: float,
    *,
    cwd: str | None = None,
    event_name: str = "pre_invocation",
) -> None:
    """Shared federated search → filter → emit pipeline for both hooks.

    A hook must never disturb the host: every step — connecting, searching,
    merging, and shaping the results into output — is guarded so a service
    outage or a response-shape drift degrades cleanly instead of raising a
    traceback into Claude Code / Codex. When Hebb is unreachable, knowledge
    sidecar hits still survive and render.

    Args:
        query: Search query string.
        current_session_id: Session id whose own memories are excluded from
            recall; ``""`` disables that filter.
        timeout: Per-request HTTP timeout in seconds for the Hebb client.
        cwd: Optional working directory for repository scoping and denylist
            resolution.
        event_name: Audit event label (``session_start`` or ``pre_invocation``).
    """
    raw_holder: list[list[dict[str, Any]]] = []

    def _hebb_fetcher() -> list[dict[str, Any]]:
        client = get_client(timeout=timeout)
        try:
            raw_hits, cross_hits = _fetch_raw_and_cross(client, query, current_session_id, cwd)
            raw_holder.append(raw_hits)
            return cross_hits
        finally:
            client.close()

    kb_enabled, settings = _load_federated_settings()
    try:
        hebb_hits, kb_hits = federated_recall(
            query,
            hebb_fetcher=_hebb_fetcher,
            settings=settings,
            cwd=cwd,
            limit=_KB_TOP_K if kb_enabled else 0,
        )
    except Exception:
        logger.debug("Federated memory recall failed", exc_info=True)
        return

    raw = raw_holder[0] if raw_holder else []
    if _skip_current_session_dominant(raw, hebb_hits, current_session_id):
        if not kb_hits:
            write_audit_event(
                "skipped_current_session_dominant",
                {
                    "outcome": "session_dominant",
                    "hook": event_name,
                    "session_id": current_session_id,
                    "query": query[:200],
                    "raw_count": len(raw),
                    "cross_count": len(hebb_hits),
                    "raw_top_score": _top_score(raw),
                    "cross_top_score": _top_score(hebb_hits),
                    "raw_top": summarize_hits(raw, limit=3),
                },
            )
            return
        hebb_hits = []

    results = merge_federated_candidates(
        hebb_hits,
        kb_hits,
        max_total=_TOP_K_RETURN,
        per_source_quota=_PER_SOURCE_QUOTA,
    )

    if not results:
        write_audit_event(
            event_name,
            {
                "outcome": "empty",
                "session_id": current_session_id,
                "query": query[:200],
                "raw_count": len(raw),
                "injected_count": 0,
            },
        )
        return

    try:
        _emit(results)
        write_audit_event(
            event_name,
            {
                "outcome": "injected",
                "session_id": current_session_id,
                "query": query[:200],
                "raw_count": len(raw),
                "injected_count": len(results),
                "top_score": _top_score(results),
                "hits": summarize_hits(results, limit=5),
            },
        )
    except Exception:
        # Response-shape drift (a missing ``content``/``memory`` key, a
        # non-string field) must not raise out of the hook.
        logger.debug("Memory recall output failed", exc_info=True)


def _fetch_raw_and_cross(
    client: httpx.Client,
    query: str,
    current_session_id: str,
    cwd: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Fetch raw full-corpus hits and cross-session hits, over-fetching when starved."""
    top_k = _TOP_K_FETCH
    while True:
        resp = client.post(
            "/api/v1/search",
            json={"query": query, "top_k": top_k, "strict_recall": True, **scope(cwd)},
        )
        resp.raise_for_status()
        data = resp.json()
        results = data.get("results", []) or []

        filtered = [r for r in results if not _is_current_session(r, current_session_id)]

        # Enough survivors, or the service returned fewer than we asked for
        # (so a bigger page can't help), or we've hit the over-fetch ceiling.
        if len(filtered) >= _TOP_K_RETURN or len(results) < top_k or top_k >= _TOP_K_FETCH_MAX:
            return results, filtered[:_TOP_K_RETURN]
        top_k = min(top_k * 2, _TOP_K_FETCH_MAX)


def _fetch_filtered(client: httpx.Client, query: str, current_session_id: str) -> list[dict[str, Any]]:
    """Search, then drop current-session hits, over-fetching when starved.

    Args:
        client: An open HTTP client for the Hebb Mind REST API.
        query: Search query string.
        current_session_id: Session id to exclude; ``""`` disables the filter.

    Returns:
        Up to ``_TOP_K_RETURN`` result dicts from other sessions.

    Raises:
        Exception: Propagates any HTTP / JSON error to the caller, which logs
            it at debug and degrades to a no-op.
    """
    _, filtered = _fetch_raw_and_cross(client, query, current_session_id)
    return filtered


def _is_current_session(result: dict[str, Any], current_session_id: str) -> bool:
    """True when a result belongs to the session that triggered the recall."""
    if not current_session_id:
        return False
    mem = result.get("memory") or {}
    meta = mem.get("metadata") or {}
    return bool(meta.get("session_id") == current_session_id)


def _emit(results: list[dict[str, Any]]) -> None:
    """Render filtered results as a ``<cross-session-memory>`` block.

    Each result is shaped defensively: a malformed entry (no ``memory`` or no
    ``content``) is skipped rather than allowed to raise out of the hook.

    Args:
        results: Filtered search-result dicts to render.
    """
    lines: list[str] = []
    for r in results:
        mem = r.get("memory") or {}
        content = str(mem.get("content") or "")
        if not content:
            continue
        if len(content) > _MAX_INJECT_CHARS:
            content = content[:_MAX_INJECT_CHARS] + "..."
        score = r.get("score", 0) or 0
        partition = mem.get("partition_id", "")
        tags = mem.get("tags") or []
        tag_str = f" tags=[{', '.join(tags)}]" if tags else ""
        lines.append(f"[{partition}] (score={score:.2f}{tag_str}) {content}")

    if not lines:
        return

    output = "\n".join(lines)
    sys.stdout.write(f'<cross-session-memory source="hebb" count="{len(lines)}">\n{output}\n</cross-session-memory>\n')

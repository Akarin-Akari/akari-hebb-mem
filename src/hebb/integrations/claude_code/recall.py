"""SessionStart and UserPromptSubmit hooks — recall cross-session memories."""

from __future__ import annotations

import inspect
import json
import logging
import math
import os
import re
import sys
import threading
from typing import Any

import httpx

from hebb.config.settings import Settings
from hebb.config.workspace import resolve_workspace
from hebb.ingest.noise import is_greeting_only, strip_noise
from hebb.integrations._excerpt import extract_progressive_excerpt, format_truncation_hint
from hebb.integrations.claude_code._client import (
    _FAST_PROBE_ONLY_MAX_TIMEOUT,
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
_DEFAULT_FEDERATED_TIMEOUT = float(Settings.model_fields["federated_timeout_seconds"].default)


class _HebbBranchTracker:
    """Thread-safe completion, failure, and raw-hit tracker for a federated Hebb branch.

    Prevents late-finishing daemon threads from racing with post-deadline reads
    after :func:`federated_recall` returns on timeout.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._closed = False
        self._down = False
        self._completed = False
        self._error: str | None = None
        self._raw: list[dict[str, Any]] = []
        self._cross_count: int | None = None

    def mark_down(self, error: str | None = None) -> None:
        """Record an explicit Hebb connection or search failure before deadline."""
        with self._lock:
            if not self._closed:
                self._down = True
                if error:
                    self._error = error

    def record_success(
        self,
        cross_hits: list[dict[str, Any]],
        raw_hits: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        """Record completed Hebb results unless the caller already finalized on timeout."""
        with self._lock:
            if self._closed:
                return []
            self._completed = True
            self._cross_count = len(cross_hits)
            if raw_hits is not None:
                self._raw = list(raw_hits)
            return cross_hits

    @property
    def down(self) -> bool:
        """Return whether an explicit Hebb failure was recorded."""
        with self._lock:
            return self._down

    def finalize(self, hebb_hits: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], bool, bool, str | None]:
        """Close the branch after ``federated_recall`` returns and snapshot its outcome.

        Returns:
            Tuple ``(raw_hits, hebb_down, hebb_timed_out, hebb_error)``.
            ``raw_hits`` is populated only when Hebb actually completed before
            the shared deadline.
        """
        with self._lock:
            self._closed = True
            completed_in_time = self._completed and (self._cross_count is None or len(hebb_hits) == self._cross_count)
            down = self._down
            error = self._error
            raw = list(self._raw) if completed_in_time else []

        timed_out = (not completed_in_time) and (not down) and (not hebb_hits)
        hebb_down = down or timed_out
        return raw, hebb_down, timed_out, error


def _open_hebb_client(timeout: float, *, auto_start: bool) -> httpx.Client:
    """Open a Hebb HTTP client, forwarding ``auto_start`` when supported by ``get_client``."""
    supports_auto_start = False
    try:
        supports_auto_start = "auto_start" in inspect.signature(get_client).parameters
    except (TypeError, ValueError):
        supports_auto_start = False
    if supports_auto_start:
        return get_client(timeout=timeout, auto_start=auto_start)
    return get_client(timeout=timeout)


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
        auto_start=True,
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
        timeout=4.0,
        cwd=hook_input.get("cwd"),
        event_name="pre_invocation",
        auto_start=False,
    )


def _top_score(results: list[dict[str, Any]]) -> float:
    """Return the numeric top-1 score from a result list, or 0.0 when empty."""
    if not results or not isinstance(results[0], dict):
        return 0.0
    try:
        return round(float(results[0].get("score", 0) or 0), 4)
    except (TypeError, ValueError):
        return 0.0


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


def _resolve_hook_budget(timeout: float, settings: Settings) -> float:
    """Resolve an aligned hook/federated timeout budget in seconds.

    Uses the hook's own ``timeout`` by default — including when ``hebb.json``
    was created by :func:`create_default_config` or :func:`save_settings` and
    therefore serializes the unmodified ``federated_timeout_seconds`` default
    (``2.5``) — so slow-but-valid Hebb searches (e.g. local cross-encoder
    rerank or adaptive over-fetch) are not silently collapsed to 2.5s.

    When ``federated_timeout_seconds`` is explicitly customized to a non-default
    value in ``hebb.json``, bounds both Hebb and federated recall to
    ``min(timeout, settings.federated_timeout_seconds)``.
    """
    budget = float(timeout)
    if "federated_timeout_seconds" in settings.model_fields_set:
        configured = float(settings.federated_timeout_seconds)
        if not math.isclose(configured, _DEFAULT_FEDERATED_TIMEOUT, rel_tol=0.0, abs_tol=1e-9):
            budget = min(budget, configured)
    return budget


def _recall_and_print(
    query: str,
    current_session_id: str,
    timeout: float,
    *,
    cwd: str | None = None,
    event_name: str = "pre_invocation",
    auto_start: bool | None = None,
) -> None:
    """Shared federated search → filter → emit pipeline for both hooks.

    A hook must never disturb the host: every step — loading settings,
    connecting, searching, filtering, merging, and shaping the results into
    output — is guarded so a service outage or a response-shape drift degrades
    cleanly instead of raising a traceback into Claude Code / Codex. When Hebb
    is unreachable, knowledge sidecar hits still survive and render.

    Args:
        query: Search query string.
        current_session_id: Session id whose own memories are excluded from
            recall; ``""`` disables that filter.
        timeout: Hook timeout budget in seconds, shared across the Hebb client
            and :func:`federated_recall`.
        cwd: Optional working directory for repository scoping and denylist
            resolution.
        event_name: Audit event label (``session_start`` or ``pre_invocation``).
        auto_start: Explicit override for OS service auto-start eligibility.
            ``None`` preserves the default ``timeout > 5.0`` heuristic.
    """
    tracker = _HebbBranchTracker()

    try:
        kb_enabled, settings = _load_federated_settings()
        budget = _resolve_hook_budget(timeout, settings)
        allow_auto_start = timeout > _FAST_PROBE_ONLY_MAX_TIMEOUT if auto_start is None else auto_start

        def _hebb_fetcher() -> list[dict[str, Any]]:
            try:
                client = _open_hebb_client(budget, auto_start=allow_auto_start)
            except Exception as exc:
                tracker.mark_down(str(exc))
                raise
            try:
                raw_hits, cross_hits = _fetch_raw_and_cross(client, query, current_session_id, cwd)
                return tracker.record_success(cross_hits, raw_hits)
            except Exception as exc:
                tracker.mark_down(str(exc))
                raise
            finally:
                client.close()

        hebb_hits, kb_hits = federated_recall(
            query,
            hebb_fetcher=_hebb_fetcher,
            settings=settings,
            cwd=cwd,
            limit=_KB_TOP_K if kb_enabled else 0,
            timeout=budget,
        )

        raw, hebb_down, hebb_timed_out, hebb_error = tracker.finalize(hebb_hits)
        kb_floor = float(settings.recall_final_min_score)
        if kb_floor > 0.0 and kb_hits:
            kb_hits = [
                item
                for item in kb_hits
                if isinstance(item, dict) and _top_score([item]) >= kb_floor
            ]
        hebb_suppressed: str | None = None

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
                        "hebb_count": len(hebb_hits),
                        "kb_count": 0,
                        "hebb_down": hebb_down,
                        "raw_top_score": _top_score(raw),
                        "cross_top_score": _top_score(hebb_hits),
                        "raw_top": summarize_hits(raw, limit=3),
                    },
                )
                return
            hebb_hits = []
            hebb_suppressed = "session_dominant"

        results = merge_federated_candidates(
            hebb_hits,
            kb_hits,
            max_total=_TOP_K_RETURN,
            per_source_quota=_PER_SOURCE_QUOTA,
        )

        telemetry: dict[str, Any] = {
            "hebb_count": len(hebb_hits),
            "kb_count": len(kb_hits),
            "hebb_down": hebb_down,
        }
        if hebb_timed_out:
            telemetry["hebb_timed_out"] = True
        if hebb_error:
            telemetry["hebb_error"] = hebb_error
        if hebb_suppressed:
            telemetry["hebb_suppressed"] = hebb_suppressed

        emitted = _emit(results, query=query) if results else 0
        if emitted == 0:
            write_audit_event(
                event_name,
                {
                    "outcome": "service_down" if hebb_down else "empty",
                    "session_id": current_session_id,
                    "query": query[:200],
                    "raw_count": len(raw),
                    "injected_count": 0,
                    **telemetry,
                },
            )
            return

        write_audit_event(
            event_name,
            {
                "outcome": "injected",
                "session_id": current_session_id,
                "query": query[:200],
                "raw_count": len(raw),
                "injected_count": emitted,
                "top_score": _top_score(results),
                "hits": summarize_hits(results, limit=5),
                **telemetry,
            },
        )
    except Exception as exc:
        # Guard every step (settings, search, filter, merge, emit) so a service
        # outage or response-shape drift never raises out of the hook.
        logger.debug("Federated memory recall failed", exc_info=True)
        write_audit_event(
            event_name,
            {
                "outcome": "error",
                "session_id": current_session_id,
                "query": query[:200],
                "error": str(exc),
                "hebb_down": tracker.down,
            },
        )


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
        raw_items = data.get("results", []) if isinstance(data, dict) else []
        results = [r for r in raw_items if isinstance(r, dict)] if isinstance(raw_items, list) else []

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
    if not current_session_id or not isinstance(result, dict):
        return False
    mem = result.get("memory")
    if not isinstance(mem, dict):
        return False
    meta = mem.get("metadata")
    if not isinstance(meta, dict):
        return False
    return bool(meta.get("session_id") == current_session_id)


def _emit(results: list[dict[str, Any]], *, query: str = "") -> int:
    """Render filtered results as a ``<cross-session-memory>`` block with progressive disclosure.

    Each result is shaped defensively: a malformed entry (non-dict item, no
    ``memory`` dict, or no ``content``) is skipped rather than allowed to raise
    out of the hook. Long entries (> ``_MAX_INJECT_CHARS``) render a head preview
    plus query-matched window and a ``get_memory`` hint rather than blind slicing.

    Args:
        results: Filtered search-result dicts to render.
        query: Optional search query used to anchor progressive disclosure excerpts.

    Returns:
        Number of valid memory lines written to stdout.
    """
    lines: list[str] = []
    for r in results:
        if not isinstance(r, dict):
            continue
        mem = r.get("memory")
        if not isinstance(mem, dict):
            continue
        content = str(mem.get("content") or "")
        if not content:
            continue
        total_chars = len(content)
        excerpt, truncated = extract_progressive_excerpt(content, query=query, max_chars=_MAX_INJECT_CHARS)
        try:
            score = float(r.get("score", 0) or 0)
        except (TypeError, ValueError):
            score = 0.0
        partition = mem.get("partition_id", "")
        mem_id = str(mem.get("id") or "").strip()
        raw_tags = mem.get("tags")
        tags = [str(t) for t in raw_tags] if isinstance(raw_tags, list) else []
        tag_str = f" tags=[{', '.join(tags)}]" if tags else ""
        suffix = format_truncation_hint(total_chars, mem_id) if truncated else ""
        lines.append(f"[{partition}] (score={score:.2f}{tag_str}) {excerpt}{suffix}")

    if not lines:
        return 0

    output = "\n".join(lines)
    sys.stdout.write(f'<cross-session-memory source="hebb" count="{len(lines)}">\n{output}\n</cross-session-memory>\n')
    return len(lines)

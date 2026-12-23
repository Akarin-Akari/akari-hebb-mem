"""Antigravity lifecycle hook handlers (SessionStart, PreInvocation, Stop)."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import sys
import time
from pathlib import Path
from typing import Any

import httpx

from hebb.constants import ENGINEERING_PARTITIONS
from hebb.ingest.noise import strip_noise
from hebb.integrations._project import detect_project_name
from hebb.integrations.antigravity.observer import is_domain_compatible, judge_memories, rewrite_query
from hebb.integrations.antigravity.transcript import (
    extract_last_turn,
    extract_recent_context,
    extract_user_prompt,
)
from hebb.integrations.claude_code._client import read_hook_input
from hebb.integrations.claude_code.recall import (
    _HebbBranchTracker,
    _is_current_session,
    _is_recall_worthy,
    _load_federated_settings,
    _resolve_hook_budget,
)
from hebb.integrations.claude_code.stop import _already_written
from hebb.integrations.claude_code.transcript import format_turn_memory
from hebb.integrations.engineering import scope, submission
from hebb.retrieval.domains import recall_budget
from hebb.retrieval.federated import federated_recall, merge_federated_candidates
from hebb.utils.audit_log import summarize_hits, write_audit_event
from hebb.utils.service import resolve_base_url

logger = logging.getLogger(__name__)

_PARTITION = "mem_hippocampus"
_LONG_TERM_PARTITIONS = ["mem_semantic", "mem_episodic", "mem_preference", "mem_procedural"]
_RECALL_PARTITIONS = [*_LONG_TERM_PARTITIONS, _PARTITION, *ENGINEERING_PARTITIONS]
_STARTUP_PARTITIONS = ["mem_preference", "mem_procedural"]
_STATE_FILE = Path("/tmp/hebb-agy-recall-state.json")
_MAX_STATE_ENTRIES = 100
_MAX_QUERY_LEN = 300
_MAX_INJECT_ITEMS = 2
_MAX_ITEM_CHARS = 2500
_HEAD_PREVIEW_CHARS = 450
_QUERY_TOKEN_RE = re.compile(r"[A-Za-z0-9_.\-]{2,}|[\u4e00-\u9fff]{2,6}")
_MIN_INJECT_SCORE = 0.55
_MIN_INJECT_RAW = 0.10
_OBSERVER_FLOOR_SCORE = 0.25
_OBSERVER_FLOOR_RAW = 0.01
_LLM_STEP_TIMEOUT = 4.0
_ABORT_REASONS = frozenset({"ERROR", "USER_CANCELED", "TERMINAL_CUSTOM_HOOK"})


def _emit_json(payload: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")


def _fast_client(timeout: float) -> httpx.Client | None:
    """Return an HTTP client only when the local daemon is already reachable.

    Antigravity executes hooks synchronously on the agent loop, so a dead daemon
    must degrade to a fast no-op instead of blocking 15s on service startup.
    """
    url = resolve_base_url()
    try:
        httpx.get(f"{url}/health", timeout=0.5).raise_for_status()
    except Exception:
        return None
    return httpx.Client(base_url=url, timeout=timeout)


def _extract_progressive_excerpt(content: str, query: str = "", max_chars: int = _MAX_ITEM_CHARS) -> tuple[str, bool]:
    """Return ``(excerpt, truncated)`` using head + query-matched window for long memories."""
    if len(content) <= max_chars:
        return content, False

    head_len = min(_HEAD_PREVIEW_CHARS, max_chars // 3)
    tail_budget = max_chars - head_len - 32
    tokens = [t for t in _QUERY_TOKEN_RE.findall(query) if len(t) >= 2]
    best_pos = -1
    if tokens and tail_budget > 200:
        search_region = content[head_len:].lower()
        for tok in tokens:
            pos = search_region.find(tok.lower())
            if pos != -1:
                best_pos = head_len + pos
                break

    if best_pos == -1 or best_pos <= head_len + 100:
        cut = content.rfind("\n", head_len, max_chars)
        slice_end = cut if cut > head_len else max_chars
        return content[:slice_end].rstrip(), True

    head_cut = content.rfind("\n", 0, head_len)
    head = content[: head_cut if head_cut > head_len // 2 else head_len].rstrip()
    win_start = max(head_len, best_pos - tail_budget // 3)
    nl_start = content.find("\n", win_start, best_pos)
    if nl_start != -1:
        win_start = nl_start + 1
    win_end = min(len(content), win_start + tail_budget)
    nl_end = content.rfind("\n", best_pos, win_end)
    if nl_end > win_start + 100:
        win_end = nl_end
    snippet = content[win_start:win_end].strip()
    return f"{head}\n...\n{snippet}", True


def _safe_float(value: Any, default: float = 0.0) -> float:
    """Parse a finite numeric score safely, returning *default* on invalid payloads."""
    if value is None or isinstance(value, bool):
        return default
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    return parsed if math.isfinite(parsed) else default


def _passes_observer_floor(item: Any) -> bool:
    """Return True when a candidate dict carries valid finite scores meeting observer floors."""
    if not isinstance(item, dict):
        return False
    score = _safe_float(item.get("score"), default=-1.0)
    rel = _safe_float(item.get("relevance_score"), default=-1.0)
    return score >= _OBSERVER_FLOOR_SCORE and rel >= _OBSERVER_FLOOR_RAW


def _format_memory_injection(
    results: list[dict[str, Any]],
    *,
    query: str = "",
    min_score: float = _MIN_INJECT_SCORE,
    min_raw: float = _MIN_INJECT_RAW,
) -> dict[str, Any]:
    lines: list[str] = []
    for r in results:
        if not isinstance(r, dict):
            continue
        try:
            score = float(r.get("score", 0) or 0)
            raw_rel = float(r.get("relevance_score", 0) or 0) if "relevance_score" in r else score
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(score) and math.isfinite(raw_rel)):
            continue
        if score < min_score or raw_rel < min_raw:
            continue
        mem = r.get("memory")
        if not isinstance(mem, dict):
            continue
        content = str(mem.get("content") or "").strip()
        if not content:
            continue
        total_chars = len(content)
        excerpt, truncated = _extract_progressive_excerpt(content, query=query, max_chars=_MAX_ITEM_CHARS)
        partition = mem.get("partition_id", "")
        mem_id = str(mem.get("id") or "").strip()
        id_str = f" id={mem_id}" if mem_id else ""
        raw_tags = mem.get("tags")
        tags = [str(t) for t in raw_tags[:6]] if isinstance(raw_tags, list) else []
        tag_str = f" tags=[{', '.join(tags)}]" if tags else ""
        suffix = (
            f"\n[truncated: {total_chars} chars total;{id_str} — call get_memory if full text needed]"
            if truncated
            else ""
        )
        lines.append(f"[{partition}{id_str}] (score={score:.2f}{tag_str}) {excerpt}{suffix}")
        if len(lines) >= _MAX_INJECT_ITEMS:
            break

    if not lines:
        return {}

    block = f'<cross-session-memory source="hebb" count="{len(lines)}">\n' + "\n".join(lines) + "\n</cross-session-memory>"
    return {
        "injectSteps": [
            {
                "systemMessage": {
                    "systemMessage": block,
                }
            }
        ]
    }


def _resolve_cwd(hook_input: dict[str, Any]) -> str | None:
    cwd = hook_input.get("cwd")
    if isinstance(cwd, str) and cwd:
        return cwd
    paths = hook_input.get("workspacePaths")
    if isinstance(paths, list) and paths and isinstance(paths[0], str):
        return paths[0]
    return None


def _should_recall_turn(conversation_id: str, prompt_hash: str) -> bool:
    """Only recall once per distinct user prompt in a conversation (skips tool-loop re-invocations)."""
    if not conversation_id:
        return True
    try:
        state = json.loads(_STATE_FILE.read_text(encoding="utf-8")) if _STATE_FILE.is_file() else {}
        if not isinstance(state, dict):
            state = {}
    except Exception:
        state = {}

    if state.get(conversation_id) == prompt_hash:
        return False

    state[conversation_id] = prompt_hash
    if len(state) > _MAX_STATE_ENTRIES:
        for old_key in list(state.keys())[: len(state) - _MAX_STATE_ENTRIES]:
            state.pop(old_key, None)
    try:
        _STATE_FILE.write_text(json.dumps(state), encoding="utf-8")
    except OSError:
        pass
    return True


def _fetch_scoped_pair(
    client: httpx.Client,
    query: str,
    current_session_id: str,
    partition_ids: list[str],
    top_k: int = 8,
    cwd: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return ``(raw_results, cross_session_results)`` from curated long-term partitions."""
    resp = client.post(
        "/api/v1/search",
        json={
            "query": query,
            "partition_ids": partition_ids,
            "top_k": top_k,
            "strict_recall": True,
            **scope(cwd),
        },
    )
    resp.raise_for_status()
    data = resp.json()
    raw_items = data.get("results", []) if isinstance(data, dict) else []
    raw_results = [r for r in raw_items if isinstance(r, dict)] if isinstance(raw_items, list) else []
    cross_results = [r for r in raw_results if not _is_current_session(r, current_session_id)]
    return raw_results, cross_results


def _fetch_scoped(
    client: httpx.Client,
    query: str,
    current_session_id: str,
    partition_ids: list[str],
    top_k: int = 8,
    cwd: str | None = None,
) -> list[dict[str, Any]]:
    """Query only curated long-term partitions so raw inbox chatter never pollutes prompt injection."""
    _, cross_results = _fetch_scoped_pair(
        client, query, current_session_id, partition_ids=partition_ids, top_k=top_k, cwd=cwd
    )
    return cross_results


def _run_recall(
    hook_name: str,
    query: str,
    conversation_id: str,
    timeout: float,
    *,
    partition_ids: list[str] = _LONG_TERM_PARTITIONS,
    min_score: float = _MIN_INJECT_SCORE,
    min_raw: float = _MIN_INJECT_RAW,
    cwd: str | None = None,
) -> dict[str, Any]:
    tracker = _HebbBranchTracker()
    try:
        kb_enabled, settings = _load_federated_settings()
        budget = _resolve_hook_budget(timeout, settings)

        def _hebb_fetcher() -> list[dict[str, Any]]:
            client = _fast_client(timeout=budget)
            if client is None:
                tracker.mark_down()
                return []
            try:
                hits = _fetch_scoped(client, query, conversation_id, partition_ids=partition_ids, cwd=cwd)
                return tracker.record_success(hits)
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
            limit=3 if kb_enabled else 0,
            timeout=budget,
        )
        _, hebb_down, hebb_timed_out, hebb_error = tracker.finalize(hebb_hits)
        merged = merge_federated_candidates(hebb_hits, kb_hits, max_total=4, per_source_quota=2)
        injection = _format_memory_injection(merged, query=query, min_score=min_score, min_raw=min_raw) if merged else {}
        if injection:
            decision = "injected"
        elif not merged and hebb_down:
            decision = "skipped_service_down"
        else:
            decision = "skipped_low_score"
        telemetry: dict[str, Any] = {
            "hebb_count": len(hebb_hits),
            "kb_count": len(kb_hits),
            "hebb_down": hebb_down,
        }
        if hebb_timed_out:
            telemetry["hebb_timed_out"] = True
        if hebb_error:
            telemetry["hebb_error"] = hebb_error
        write_audit_event(
            "agy_hook",
            {
                "hook": hook_name,
                "conversation_id": conversation_id,
                "query": query[:120],
                "partitions": partition_ids,
                "thresholds": {"min_score": min_score, "min_raw": min_raw},
                "decision": decision,
                **telemetry,
                "candidates": summarize_hits(merged, limit=5),
            },
        )
        return injection
    except Exception as exc:
        logger.debug("Antigravity memory recall failed", exc_info=True)
        write_audit_event(
            "agy_hook",
            {
                "hook": hook_name,
                "conversation_id": conversation_id,
                "query": query[:120],
                "decision": "error",
                "error": str(exc),
                "hebb_down": tracker.down,
            },
        )
        return {}


def handle_session_start() -> None:
    """SessionStart: inject high-signal user preferences or workflows once at startup."""
    hook_input = read_hook_input()
    conversation_id = str(hook_input.get("conversationId") or "")
    cwd = _resolve_cwd(hook_input)
    project = detect_project_name(cwd)
    query = f"{project} 用户偏好 开发规范 工作流" if project else "用户偏好 开发规范 工作流"
    _emit_json(
        _run_recall(
            "session_start",
            query=query,
            conversation_id=conversation_id,
            timeout=5.0,
            partition_ids=_STARTUP_PARTITIONS,
            min_score=0.50,
            min_raw=0.08,
            cwd=cwd,
        )
    )


def _log_pre(conversation_id: str, decision: str, **extra: Any) -> None:
    write_audit_event(
        "agy_hook",
        {"hook": "pre_invocation", "conversation_id": conversation_id, "decision": decision, **extra},
    )


def _is_current_session_dominant(
    raw_results: list[dict[str, Any]],
    cross_results: list[dict[str, Any]],
    conversation_id: str,
) -> bool:
    """Detect when top hits all belong to the active session and only weak substitutes remain."""
    if not raw_results or not conversation_id:
        return False
    if not _is_current_session(raw_results[0], conversation_id):
        return False
    if not cross_results:
        return True
    raw_top = raw_results[0]
    cross_top = cross_results[0]
    if not isinstance(raw_top, dict) or not isinstance(cross_top, dict):
        return False
    raw_top_score = _safe_float(raw_top.get("score"))
    raw_top_rel = _safe_float(raw_top.get("relevance_score"))
    cross_top_score = _safe_float(cross_top.get("score"))
    cross_top_rel = _safe_float(cross_top.get("relevance_score"))
    return cross_top_score < raw_top_score - 0.15 or (raw_top_rel >= 0.12 and cross_top_rel < 0.05)


# Backwards-compatible module alias pointing to the unified federated merger.
_merge_federated_candidates = merge_federated_candidates


def _run_observed_recall(prompt: str, context: str, conversation_id: str, cwd: str | None = None) -> dict[str, Any]:
    """Two-stage observer recall: domain rewrite -> federated search & domain gate -> judge filter."""
    raw_preview = prompt[:120]
    try:
        rw = rewrite_query(context, prompt, timeout=_LLM_STEP_TIMEOUT)
        if rw.status != "ok":
            _log_pre(conversation_id, f"skipped_rewrite_{rw.status}", query=raw_preview, rewrite_ms=rw.elapsed_ms)
            return {}
        if not rw.need_memory or not rw.query:
            _log_pre(
                conversation_id,
                "skipped_by_observer_rewrite",
                query=raw_preview,
                domain=rw.domain,
                rewrite_ms=rw.elapsed_ms,
            )
            return {}

        search_query = rw.query[:_MAX_QUERY_LEN]
        tracker = _HebbBranchTracker()
        hebb_cwd = cwd if recall_budget(prompt)[2] else None
        kb_enabled, settings = _load_federated_settings()
        budget = _resolve_hook_budget(11.0, settings)

        def _hebb_fetcher() -> list[dict[str, Any]]:
            client = _fast_client(timeout=budget)
            if client is None:
                tracker.mark_down()
                return []
            try:
                raw_hits, cross_hits = _fetch_scoped_pair(
                    client, search_query, conversation_id, _RECALL_PARTITIONS, 8, hebb_cwd
                )
                return tracker.record_success(cross_hits, raw_hits)
            except Exception as exc:
                tracker.mark_down(str(exc))
                raise
            finally:
                client.close()

        results, akari_results = federated_recall(
            search_query,
            hebb_fetcher=_hebb_fetcher,
            settings=settings,
            cwd=cwd,
            limit=3 if kb_enabled else 0,
            timeout=budget,
        )
        raw_results, hebb_down, hebb_timed_out, hebb_error = tracker.finalize(results)
        federated_meta: dict[str, Any] = {
            "hebb_count": len(results),
            "kb_count": len(akari_results),
            "hebb_down": hebb_down,
        }
        if hebb_timed_out:
            federated_meta["hebb_timed_out"] = True
        if hebb_error:
            federated_meta["hebb_error"] = hebb_error

        is_session_dominant = _is_current_session_dominant(raw_results, results, conversation_id)
        if is_session_dominant and not akari_results:
            _log_pre(
                conversation_id,
                "skipped_current_session_dominant",
                query=raw_preview,
                domain=rw.domain,
                rewritten_query=search_query[:120],
                rewrite_ms=rw.elapsed_ms,
                candidates=summarize_hits(results, limit=5),
                **federated_meta,
            )
            return {}

        floor_pool = [] if is_session_dominant else [r for r in results if _passes_observer_floor(r)]
        if not floor_pool and not akari_results:
            _log_pre(
                conversation_id,
                "skipped_service_down" if hebb_down else "skipped_low_score",
                query=raw_preview,
                domain=rw.domain,
                rewritten_query=search_query[:120],
                rewrite_ms=rw.elapsed_ms,
                candidates=summarize_hits(results, limit=5),
                **federated_meta,
            )
            return {}

        hebb_domain_pool = [
            r
            for r in floor_pool
            if isinstance(r.get("memory"), dict) and is_domain_compatible(rw.domain, r["memory"])
        ]
        akari_domain_pool = [
            r
            for r in akari_results
            if isinstance(r, dict) and isinstance(r.get("memory"), dict) and is_domain_compatible(rw.domain, r["memory"])
        ]
        domain_dropped = (len(floor_pool) - len(hebb_domain_pool)) + (len(akari_results) - len(akari_domain_pool))
        pool = merge_federated_candidates(hebb_domain_pool, akari_domain_pool, max_total=4, per_source_quota=2)
        if not pool:
            _log_pre(
                conversation_id,
                "skipped_domain_mismatch",
                query=raw_preview,
                domain=rw.domain,
                domain_dropped=domain_dropped,
                rewritten_query=search_query[:120],
                rewrite_ms=rw.elapsed_ms,
                candidates=summarize_hits([*floor_pool, *akari_results], limit=5),
                **federated_meta,
            )
            return {}

        jd = judge_memories(context, prompt, pool, max_keep=_MAX_INJECT_ITEMS, timeout=_LLM_STEP_TIMEOUT)
        cand_summary = summarize_hits(pool, limit=4)
        if jd.status != "ok":
            _log_pre(
                conversation_id,
                f"skipped_judge_{jd.status}",
                query=raw_preview,
                domain=rw.domain,
                domain_dropped=domain_dropped,
                rewritten_query=search_query[:120],
                rewrite_ms=rw.elapsed_ms,
                judge_ms=jd.elapsed_ms,
                candidates=cand_summary,
                **federated_meta,
            )
            return {}
        if not jd.kept_indices:
            _log_pre(
                conversation_id,
                "skipped_by_judge",
                query=raw_preview,
                domain=rw.domain,
                domain_dropped=domain_dropped,
                rewritten_query=search_query[:120],
                rewrite_ms=rw.elapsed_ms,
                judge_ms=jd.elapsed_ms,
                judge_topic=jd.topic,
                judge_reason=jd.reason,
                candidates=cand_summary,
                **federated_meta,
            )
            return {}

        chosen = [pool[i] for i in jd.kept_indices]
        injection = _format_memory_injection(chosen, query=search_query, min_score=0.0, min_raw=0.0)
        _log_pre(
            conversation_id,
            "injected" if injection else "skipped_empty",
            query=raw_preview,
            domain=rw.domain,
            domain_dropped=domain_dropped,
            rewritten_query=search_query[:120],
            rewrite_ms=rw.elapsed_ms,
            judge_ms=jd.elapsed_ms,
            judge_topic=jd.topic,
            judge_keep=[i + 1 for i in jd.kept_indices],
            judge_reason=jd.reason,
            candidates=cand_summary,
            **federated_meta,
        )
        return injection
    except Exception as exc:
        logger.debug("Antigravity observed recall failed", exc_info=True)
        _log_pre(conversation_id, "error", query=raw_preview, error=str(exc))
        return {}


def handle_pre_invocation() -> None:
    """PreInvocation: recall context-verified memories once per distinct user prompt."""
    hook_input = read_hook_input()
    conversation_id = str(hook_input.get("conversationId") or "")
    raw_input = str(hook_input.get("lastUserInput") or "")
    prompt = strip_noise(extract_user_prompt(raw_input))
    if not _is_recall_worthy(prompt):
        _log_pre(conversation_id, "skipped_short", query=prompt[:120])
        _emit_json({})
        return

    prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]
    if not _should_recall_turn(conversation_id, prompt_hash):
        _emit_json({})
        return

    transcript_path = str(hook_input.get("transcriptPath") or "")
    context = extract_recent_context(transcript_path, max_turns=2, current_prompt=prompt)
    _emit_json(_run_observed_recall(prompt=prompt, context=context, conversation_id=conversation_id, cwd=_resolve_cwd(hook_input)))


def _log_stop(conversation_id: str, decision: str, **extra: Any) -> None:
    write_audit_event(
        "agy_hook",
        {"hook": "stop", "conversation_id": conversation_id, "decision": decision, **extra},
    )


def handle_stop() -> None:
    """Stop: record the last completed user-assistant turn into ``mem_hippocampus``."""
    started = time.monotonic()
    hook_input = read_hook_input()
    conversation_id = str(hook_input.get("conversationId") or "")
    if hook_input.get("continuationActive"):
        _log_stop(conversation_id, "skipped_continuation")
        _emit_json({})
        return
    reason = str(hook_input.get("terminationReason") or "")
    if reason in _ABORT_REASONS:
        _log_stop(conversation_id, "skipped_abort", reason=reason)
        _emit_json({})
        return

    transcript_path = str(hook_input.get("transcriptPath") or "")
    if not transcript_path:
        _log_stop(conversation_id, "skipped_no_transcript")
        _emit_json({})
        return

    summary = extract_last_turn(transcript_path, **scope(_resolve_cwd(hook_input), capture=True))
    if summary is None or not summary.user_input:
        _log_stop(conversation_id, "skipped_empty_or_short", reason=reason)
        _emit_json({})
        return

    client = _fast_client(timeout=15.0)
    if client is None:
        _log_stop(conversation_id, "skipped_service_down", turn=summary.turn)
        _emit_json({})
        return

    project = detect_project_name(_resolve_cwd(hook_input))
    content = format_turn_memory(summary, session_id=conversation_id)
    tags = [project] if project else []
    metadata: dict[str, object] = {
        "session_id": conversation_id,
        "tools": summary.tools,
        "mcps": summary.mcps,
    }
    evidence = submission(client, summary.observation)
    capture_project = summary.observation.get("project") if evidence else None
    if capture_project:
        metadata["capture_project"] = capture_project
    if summary.turn is not None:
        metadata["turn"] = summary.turn

    try:
        if summary.turn is not None and _already_written(client, conversation_id, summary.turn, "hook:antigravity-stop", capture_project):
            _log_stop(conversation_id, "skipped_duplicate", turn=summary.turn)
            _emit_json({})
            return
        resp = client.post(
            "/api/v1/memories",
            json={
                "content": content,
                "partition_id": _PARTITION,
                "importance_score": 4.0,
                "tags": tags,
                "metadata": metadata,
                **evidence,
                "source": "hook:antigravity-stop",
            },
        )
        resp.raise_for_status()
        elapsed_ms = round((time.monotonic() - started) * 1000, 1)
        _log_stop(
            conversation_id,
            "written",
            turn=summary.turn,
            chars=len(content),
            tags=tags,
            elapsed_ms=elapsed_ms,
            query=summary.user_input[:120],
        )
    except Exception as exc:
        logger.debug("Antigravity Stop turn write failed", exc_info=True)
        _log_stop(conversation_id, "error", turn=summary.turn, error=str(exc))
    finally:
        client.close()

    _emit_json({})

"""Antigravity lifecycle hook handlers (SessionStart, PreInvocation, Stop)."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx

from hebb.constants import ENGINEERING_PARTITIONS
from hebb.ingest.noise import strip_noise
from hebb.integrations._project import detect_project_name
from hebb.integrations.antigravity.akari_mem import search_akari_mem
from hebb.integrations.antigravity.observer import is_domain_compatible, judge_memories, rewrite_query
from hebb.integrations.antigravity.transcript import (
    extract_last_turn,
    extract_recent_context,
    extract_user_prompt,
)
from hebb.integrations.claude_code._client import read_hook_input
from hebb.integrations.claude_code.recall import _is_current_session, _is_recall_worthy
from hebb.integrations.claude_code.stop import _already_written
from hebb.integrations.claude_code.transcript import format_turn_memory
from hebb.integrations.engineering import scope, submission
from hebb.retrieval.domains import recall_budget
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
_MIN_PROMPT_LEN = 4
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


def _format_memory_injection(
    results: list[dict[str, Any]],
    *,
    query: str = "",
    min_score: float = _MIN_INJECT_SCORE,
    min_raw: float = _MIN_INJECT_RAW,
) -> dict[str, Any]:
    lines: list[str] = []
    for r in results:
        score = float(r.get("score", 0) or 0)
        raw_rel = float(r.get("relevance_score", 0) or 0)
        if score < min_score or raw_rel < min_raw:
            continue
        mem = r.get("memory") or {}
        content = str(mem.get("content") or "").strip()
        if not content:
            continue
        total_chars = len(content)
        excerpt, truncated = _extract_progressive_excerpt(content, query=query, max_chars=_MAX_ITEM_CHARS)
        partition = mem.get("partition_id", "")
        mem_id = str(mem.get("id") or "").strip()
        id_str = f" id={mem_id}" if mem_id else ""
        tags = mem.get("tags") or []
        tag_str = f" tags=[{', '.join(tags[:6])}]" if tags else ""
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
    raw_results = resp.json().get("results", []) or []
    cross_results = [r for r in raw_results if not _is_current_session(r, current_session_id)]
    return raw_results, cross_results


def _fetch_scoped(
    client: httpx.Client,
    query: str,
    current_session_id: str,
    partition_ids: list[str],
    top_k: int = 8,
) -> list[dict[str, Any]]:
    """Query only curated long-term partitions so raw inbox chatter never pollutes prompt injection."""
    _, cross_results = _fetch_scoped_pair(
        client, query, current_session_id, partition_ids=partition_ids, top_k=top_k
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
) -> dict[str, Any]:
    client = _fast_client(timeout=timeout)
    if client is None:
        write_audit_event(
            "agy_hook",
            {"hook": hook_name, "conversation_id": conversation_id, "query": query[:120], "decision": "skipped_service_down"},
        )
        return {}
    try:
        results = _fetch_scoped(client, query, conversation_id, partition_ids=partition_ids)
        injection = _format_memory_injection(results, min_score=min_score, min_raw=min_raw) if results else {}
        decision = "injected" if injection else "skipped_low_score"
        write_audit_event(
            "agy_hook",
            {
                "hook": hook_name,
                "conversation_id": conversation_id,
                "query": query[:120],
                "partitions": partition_ids,
                "thresholds": {"min_score": min_score, "min_raw": min_raw},
                "decision": decision,
                "candidates": summarize_hits(results, limit=5),
            },
        )
        return injection
    except Exception as exc:
        logger.debug("Antigravity memory recall failed", exc_info=True)
        write_audit_event(
            "agy_hook",
            {"hook": hook_name, "conversation_id": conversation_id, "query": query[:120], "decision": "error", "error": str(exc)},
        )
        return {}
    finally:
        client.close()


def handle_session_start() -> None:
    """SessionStart: inject high-signal user preferences or workflows once at startup."""
    hook_input = read_hook_input()
    conversation_id = str(hook_input.get("conversationId") or "")
    project = detect_project_name(_resolve_cwd(hook_input))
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
    raw_top_score = float(raw_results[0].get("score", 0) or 0)
    raw_top_rel = float(raw_results[0].get("relevance_score", 0) or 0)
    cross_top_score = float(cross_results[0].get("score", 0) or 0)
    cross_top_rel = float(cross_results[0].get("relevance_score", 0) or 0)
    return cross_top_score < raw_top_score - 0.15 or (raw_top_rel >= 0.12 and cross_top_rel < 0.05)


def _content_fingerprint(item: dict[str, Any]) -> str:
    content = str((item.get("memory") or {}).get("content") or "")
    return re.sub(r"\s+", "", content)[:80].lower()


def _merge_federated_candidates(
    hebb_pool: list[dict[str, Any]],
    akari_pool: list[dict[str, Any]],
    *,
    max_total: int = 4,
    per_source_quota: int = 2,
) -> list[dict[str, Any]]:
    """Interleave ``hebb`` and ``akari-mem`` hits with deduplication and fair quota."""
    merged: list[dict[str, Any]] = []
    seen_fp: set[str] = set()

    def _try_add(item: dict[str, Any]) -> bool:
        fp = _content_fingerprint(item)
        if fp and fp in seen_fp:
            return False
        if fp:
            seen_fp.add(fp)
        merged.append(item)
        return True

    h_idx = 0
    a_idx = 0
    for _ in range(per_source_quota):
        while h_idx < len(hebb_pool):
            added = _try_add(hebb_pool[h_idx])
            h_idx += 1
            if added:
                break
        while a_idx < len(akari_pool):
            added = _try_add(akari_pool[a_idx])
            a_idx += 1
            if added:
                break

    for item in [*hebb_pool[h_idx:], *akari_pool[a_idx:]]:
        if len(merged) >= max_total:
            break
        _try_add(item)

    return merged[:max_total]


def _run_observed_recall(prompt: str, context: str, conversation_id: str, cwd: str | None = None) -> dict[str, Any]:
    """Two-stage observer recall: domain rewrite -> federated search & domain gate -> judge filter."""
    raw_preview = prompt[:120]
    client = _fast_client(timeout=11.0)
    if client is None:
        _log_pre(conversation_id, "skipped_service_down", query=raw_preview)
        return {}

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
        with ThreadPoolExecutor(max_workers=2) as pool_exec:
            hebb_fut = pool_exec.submit(
                _fetch_scoped_pair, client, search_query, conversation_id, _RECALL_PARTITIONS, 8,
                cwd if recall_budget(prompt)[2] else None,
            )
            akari_fut = pool_exec.submit(
                search_akari_mem,
                search_query,
                limit=3,
                http_timeout=2.0,
                hebb_url=str(client.base_url),
            )
            raw_results, results = hebb_fut.result()
            try:
                akari_results = akari_fut.result()
            except Exception:
                akari_results = []

        if _is_current_session_dominant(raw_results, results, conversation_id) and not akari_results:
            _log_pre(
                conversation_id,
                "skipped_current_session_dominant",
                query=raw_preview,
                domain=rw.domain,
                rewritten_query=search_query[:120],
                rewrite_ms=rw.elapsed_ms,
                candidates=summarize_hits(results, limit=5),
            )
            return {}

        floor_pool = (
            []
            if _is_current_session_dominant(raw_results, results, conversation_id)
            else [
                r
                for r in results
                if float(r.get("score", 0) or 0) >= _OBSERVER_FLOOR_SCORE
                and float(r.get("relevance_score", 0) or 0) >= _OBSERVER_FLOOR_RAW
            ]
        )
        if not floor_pool and not akari_results:
            _log_pre(
                conversation_id,
                "skipped_low_score",
                query=raw_preview,
                domain=rw.domain,
                rewritten_query=search_query[:120],
                rewrite_ms=rw.elapsed_ms,
                candidates=summarize_hits(results, limit=5),
            )
            return {}

        hebb_domain_pool = [r for r in floor_pool if is_domain_compatible(rw.domain, r.get("memory") or {})]
        akari_domain_pool = [r for r in akari_results if is_domain_compatible(rw.domain, r.get("memory") or {})]
        domain_dropped = (len(floor_pool) - len(hebb_domain_pool)) + (len(akari_results) - len(akari_domain_pool))
        pool = _merge_federated_candidates(hebb_domain_pool, akari_domain_pool, max_total=4)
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
        )
        return injection
    except Exception as exc:
        logger.debug("Antigravity observed recall failed", exc_info=True)
        _log_pre(conversation_id, "error", query=raw_preview, error=str(exc))
        return {}
    finally:
        client.close()


def handle_pre_invocation() -> None:
    """PreInvocation: recall context-verified memories once per distinct user prompt."""
    hook_input = read_hook_input()
    conversation_id = str(hook_input.get("conversationId") or "")
    raw_input = str(hook_input.get("lastUserInput") or "")
    prompt = strip_noise(extract_user_prompt(raw_input))
    if len(prompt) < _MIN_PROMPT_LEN or not _is_recall_worthy(prompt):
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

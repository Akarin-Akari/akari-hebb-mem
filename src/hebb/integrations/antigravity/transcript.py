"""Parse Antigravity JSONL transcripts to extract turn summaries."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from hebb.ingest.noise import clean_user_input
from hebb.integrations.claude_code.transcript import TurnSummary
from hebb.integrations.engineering import CaptureScope, observe

_USER_REQUEST_RE = re.compile(r"<USER_REQUEST>\s*(.*?)\s*</USER_REQUEST>", re.DOTALL)
_ADDITIONAL_METADATA_RE = re.compile(r"<ADDITIONAL_METADATA>.*?</ADDITIONAL_METADATA>", re.DOTALL)
_MAX_USER_LEN = 7500
_MAX_ASSISTANT_LEN = 2000
_MIN_USER_LEN = 4


def extract_user_prompt(raw: str) -> str:
    """Extract clean human text from an Antigravity ``USER_INPUT`` or ``lastUserInput`` string."""
    if not raw:
        return ""
    matches = _USER_REQUEST_RE.findall(raw)
    text = matches[-1] if matches else _ADDITIONAL_METADATA_RE.sub("", raw)
    return clean_user_input(text).strip()


def _dedup(items: list[str]) -> list[str]:
    return list(dict.fromkeys(items))


def _parse_entries(transcript_path: str | Path) -> list[dict[str, Any]]:
    path = Path(transcript_path)
    try:
        raw_lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []

    entries: list[dict[str, Any]] = []
    for line in raw_lines:
        stripped = line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            entries.append(obj)
    return entries


def _human_turn_indices(entries: list[dict[str, Any]]) -> list[int]:
    return [
        i
        for i, item in enumerate(entries)
        if item.get("type") == "USER_INPUT"
        and item.get("source") == "USER_EXPLICIT"
        and extract_user_prompt(str(item.get("content", "")))
    ]


def _last_model_reply(segment: list[dict[str, Any]], max_len: int) -> str:
    for item in reversed(segment):
        if item.get("type") == "PLANNER_RESPONSE" and item.get("source") == "MODEL":
            reply = str(item.get("content") or "").strip()
            if reply:
                return reply[:max_len] + "..." if len(reply) > max_len else reply
    return ""


def extract_recent_context(
    transcript_path: str | Path,
    *,
    max_turns: int = 2,
    current_prompt: str = "",
) -> str:
    """Return a compact summary of the previous completed turns before the current prompt."""
    if not transcript_path or max_turns <= 0:
        return ""
    entries = _parse_entries(transcript_path)
    human_indices = _human_turn_indices(entries)
    if not human_indices:
        return ""

    # Antigravity may append the active prompt to transcript.jsonl before PreInvocation runs.
    end_idx = len(human_indices)
    last_prompt = extract_user_prompt(str(entries[human_indices[-1]].get("content", "")))
    cur_norm = current_prompt.strip()
    if cur_norm and (last_prompt == cur_norm or last_prompt.startswith(cur_norm[:80])):
        end_idx -= 1

    start_idx = max(0, end_idx - max_turns)
    blocks: list[str] = []
    for pos in range(start_idx, end_idx):
        u_idx = human_indices[pos]
        next_idx = human_indices[pos + 1] if pos + 1 < len(human_indices) else len(entries)
        u_text = extract_user_prompt(str(entries[u_idx].get("content", "")))
        if len(u_text) > 160:
            u_text = u_text[:160] + "..."
        a_text = _last_model_reply(entries[u_idx + 1 : next_idx], max_len=200)
        lines = [f"U: {u_text}"]
        if a_text:
            lines.append(f"A: {a_text}")
        blocks.append("\n".join(lines))
    return "\n".join(blocks)


def extract_last_turn(
    transcript_path: str | Path, *, engineering_scope: CaptureScope | None = None
) -> TurnSummary | None:
    """Extract the last human turn and assistant reply from an Antigravity ``transcript.jsonl``."""
    entries = _parse_entries(transcript_path)
    human_indices = _human_turn_indices(entries)
    if not human_indices:
        return None

    last_user_idx = human_indices[-1]
    user_text = extract_user_prompt(str(entries[last_user_idx].get("content", "")))
    if len(user_text) < _MIN_USER_LEN:
        return None
    if len(user_text) > _MAX_USER_LEN:
        user_text = user_text[:_MAX_USER_LEN] + "..."

    summary = TurnSummary(user_input=user_text, turn=len(human_indices) - 1)
    segment = entries[last_user_idx + 1 :]

    for item in segment:
        if item.get("type") != "PLANNER_RESPONSE":
            continue
        for tc in item.get("tool_calls") or []:
            if not isinstance(tc, dict):
                continue
            name = tc.get("name")
            if not isinstance(name, str) or not name:
                continue
            if name == "call_mcp_tool" and isinstance(tc.get("args"), dict):
                srv = tc["args"].get("ServerName")
                if isinstance(srv, str) and srv:
                    summary.mcps.append(srv)
                    continue
            summary.tools.append(name)

    summary.assistant_output = _last_model_reply(segment, max_len=_MAX_ASSISTANT_LEN)
    if not summary.assistant_output:
        return None

    if engineering_scope and summary.turn is not None:
        summary.observation = observe("antigravity", segment, *engineering_scope)

    summary.tools = _dedup(summary.tools)
    summary.mcps = _dedup(summary.mcps)
    return summary

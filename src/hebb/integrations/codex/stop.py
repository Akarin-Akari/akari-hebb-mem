"""Codex Stop hook — record the completed turn as one memory."""

from __future__ import annotations

import logging

import httpx

from hebb.integrations._project import detect_project_name
from hebb.integrations.claude_code._client import (
    get_client,
    read_hook_input,
    resolve_session_id,
)
from hebb.integrations.claude_code.stop import _already_written
from hebb.integrations.claude_code.transcript import TurnSummary, format_turn_memory
from hebb.integrations.codex.transcript import extract_last_turn
from hebb.integrations.engineering import scope, submission

logger = logging.getLogger(__name__)

_PARTITION = "mem_hippocampus"


def handle() -> None:
    """Record the final Codex turn supplied to a ``Stop`` hook."""
    hook_input = read_hook_input()
    transcript_path = hook_input.get("transcript_path")
    if not isinstance(transcript_path, str) or not transcript_path:
        return

    session_id = resolve_session_id(hook_input)
    project = detect_project_name(hook_input.get("cwd"))
    assistant = hook_input.get("last_assistant_message")
    assistant_text = assistant if isinstance(assistant, str) else None

    try:
        turn = extract_last_turn(
            transcript_path, last_assistant_message=assistant_text, **scope(hook_input.get("cwd"), capture=True)
        )
    except (OSError, ValueError):
        logger.debug("Codex transcript parsing failed", exc_info=True)
        return
    if turn is None:
        return

    try:
        client = get_client(timeout=30)
    except Exception:
        logger.debug("Could not connect to Hebb Mind service", exc_info=True)
        return

    try:
        _record_turn(
            client,
            turn.summary,
            timestamp=turn.timestamp,
            session_id=session_id,
            turn_id=str(hook_input.get("turn_id", "") or ""),
            project=project,
        )
    finally:
        client.close()


def _record_turn(
    client: httpx.Client,
    summary: TurnSummary,
    *,
    timestamp: str | None,
    session_id: str,
    turn_id: str,
    project: str | None,
) -> None:
    """Write one parsed Codex turn unless it was already captured.

    Args:
        client: Connected Hebb Mind HTTP client.
        summary: Parsed turn summary.
        timestamp: User-message timestamp from the rollout.
        session_id: Codex session identifier.
        turn_id: Codex turn identifier.
        project: Detected project tag.
    """
    content = format_turn_memory(summary, session_id=session_id, timestamp=timestamp)
    metadata: dict[str, object] = {
        "session_id": session_id,
        "host": "codex",
        "tools": summary.tools,
        "mcps": summary.mcps,
    }
    evidence = submission(client, summary.observation)
    capture_project = summary.observation.get("project") if evidence else None
    if summary.turn is not None and _already_written(
        client, session_id, summary.turn, "hook:codex-stop", capture_project
    ):
        return

    if capture_project:
        metadata["capture_project"] = capture_project
    if summary.turn is not None:
        metadata["turn"] = summary.turn
    if turn_id:
        metadata["turn_id"] = turn_id

    try:
        response = client.post(
            "/api/v1/memories",
            json={
                "content": content,
                "partition_id": _PARTITION,
                "importance_score": 4.0,
                "tags": [project] if project else [],
                "metadata": metadata,
                **evidence,
                "source": "hook:codex-stop",
            },
        )
        response.raise_for_status()
    except Exception:
        logger.debug("Codex turn memory write failed", exc_info=True)

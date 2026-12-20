"""Local evidence selection. Only references, never model prose, reach memory."""

from __future__ import annotations

import json
import re

import httpx

from hebb.config.settings import Settings
from hebb.constants import PartitionType
from hebb.integrations.engineering import Event, validate_events, verification
from hebb.models.memory import MemoryCreate, MemoryMetadata


def dialogue_topics(content: str) -> list[str]:
    """Keep only a fixed vocabulary from the corresponding conversation."""
    vocabulary = {
        "dependency": r"install|dependenc|依赖|安装",
        "debug": r"debug|error|fail|fix|修复|错误|排查|失败",
        "test": r"pytest|test|复测|测试",
        "build": r"build|构建",
        "database": r"sqlite|database|数据库",
    }
    return [key for key, pattern in vocabulary.items() if re.search(pattern, content, re.I)]


async def select_evidence(settings: Settings, events: list[Event], topics: list[str] | None = None) -> list[int]:
    """Select grounded evidence with the observer or consolidation model.

    Args:
        settings: Local endpoint settings.
        events: Sanitized calls in invocation order.
        topics: Conversation topics for the consolidation pass only.
    Returns:
        Validated event indices.
    Raises:
        ValueError: Invalid endpoint, model, evidence or model response.
        httpx.HTTPError: Local model unavailable.
    """
    validate_events(events)
    model = settings.observer_llm_model if topics is None else settings.llm_model
    url = settings.observer_llm_base_url if topics is None else settings.llm_base_url
    key = settings.observer_llm_api_key if topics is None else settings.llm_api_key
    endpoint = httpx.URL((url or "").rstrip("/") + "/chat/completions")
    if not model or endpoint.host not in ("127.0.0.1", "localhost", "::1") or endpoint.scheme not in ("http", "https"):
        raise ValueError("Local model required")
    prompt = "Select key failed attempts, changes and verification evidence. Never infer causes. Return only JSON with ids, a nonempty array of zero-based event indices."
    if topics is not None:
        prompt += f" Prioritize evidence relevant to the conversation topics {topics}."
    prompt += ' Output exactly one object with exactly one key "ids". Format: {"ids":[0]}. Use only indices present in the input.'
    rows = [
        dict(index=i, **{k: v for k, v in e.items() if k not in ("id", "start", "end")}) for i, e in enumerate(events)
    ]
    async with httpx.AsyncClient(timeout=90, trust_env=False) as client:
        response = await client.post(
            endpoint,
            headers={"Authorization": f"Bearer {key}"} if key else {},
            json={
                "model": model.removeprefix("openai/"),
                "temperature": 0,
                "max_tokens": 512,
                "chat_template_kwargs": {"enable_thinking": False},
                "messages": [{"role": "system", "content": prompt}, {"role": "user", "content": json.dumps(rows)}],
            },
        )
        response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"]
    ids = json.loads(content.strip().removeprefix("```json").removesuffix("```"))["ids"]
    if not isinstance(ids, list) or not ids or any(type(i) is not int or not 0 <= i < len(events) for i in ids):
        raise ValueError("Invalid references")
    return sorted(set(ids))


def render(meta: MemoryMetadata, ids: list[int], *, consolidated: bool = False) -> MemoryCreate:
    """Render immutable evidence independently of model claims."""
    evidence = meta.model_extra or {}
    events = validate_events(evidence["events"])
    topics = evidence["topics"]
    state = verification(events)
    labels = {"passed": "已通过", "failed": "仍失败", "unverified": "未验证"}
    lines = [f"{labels[state]} ({state})"]
    if consolidated:
        lines.extend(topics)
    for i, e in enumerate(events):
        if i not in ids and e["op"] == "read" and e["state"] != "failed":
            continue
        fields = [
            e["op"],
            e.get("path"),
            *e.get("paths", []),
            e.get("target"),
            e["state"],
            e.get("error"),
            e.get("module"),
        ]
        fields.extend(f"{k}={e[k]}" for k in ("exit", "passed", "failed", "error_count") if k in e)
        lines.append(" ".join(x for x in fields if x))
    details = {"verification": state, "evidence_ids": [events[i]["id"] for i in ids]}
    return MemoryCreate(
        content=" | ".join(lines)[:10000],
        source="engineering",
        partition_id=PartitionType.ENGINEERING.value if consolidated else PartitionType.ENGINEERING_PENDING.value,
        importance_score=6,
        tags=["engineering", *topics],
        metadata=meta.model_copy(update=details),
    )

"""Unit tests for Antigravity observer need-gate prompt anchors and rewrite parsing."""

from __future__ import annotations

import pytest

from hebb.integrations.antigravity import observer


def test_rewrite_prompt_contains_few_shot_anchors_and_bias_rule() -> None:
    prompt = observer._REWRITE_SYSTEM_PROMPT
    # Three practical anchor categories: troubleshooting/errors, past references, acknowledgements
    assert "报错" in prompt and "排查" in prompt
    assert "上次" in prompt and "之前" in prompt
    assert "好的" in prompt and "继续" in prompt and "先这样" in prompt
    # Tie-breaker rule favoring recall over false negatives
    assert "拿不准就 true" in prompt
    assert "下游把关员" in prompt


def test_rewrite_query_parses_need_true_and_false(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        observer,
        "_call_observer_llm",
        lambda *_args, **_kwargs: (
            {"need": True, "domain": "tech_eng", "query": "Hebb MCP 超时排查"},
            "ok",
            12.3,
        ),
    )
    decision = observer.rewrite_query("近期聊MCP", "这个报错怎么排查")
    assert decision.need_memory is True
    assert decision.domain == "tech_eng"
    assert decision.query == "Hebb MCP 超时排查"

    monkeypatch.setattr(
        observer,
        "_call_observer_llm",
        lambda *_args, **_kwargs: ({"need": False, "domain": "any", "query": ""}, "ok", 5.0),
    )
    ack = observer.rewrite_query("", "好的，先这样")
    assert ack.need_memory is False
    assert ack.query == ""

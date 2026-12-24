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


def test_observer_timeout_setting_and_no_proxy_client(monkeypatch: pytest.MonkeyPatch) -> None:
    """Observer LLM uses trust_env=False and respects configurable cold-start timeout (default 15s)."""
    from unittest.mock import MagicMock

    from hebb.config.settings import Settings
    from hebb.integrations.antigravity import hooks as agy_hooks

    assert Settings().observer_llm_timeout_seconds == 20.0
    assert agy_hooks._LLM_STEP_TIMEOUT == 20.0

    fake_resp = MagicMock()
    fake_resp.raise_for_status.return_value = None
    fake_resp.json.return_value = {
        "choices": [{"message": {"content": '{"need": true, "domain": "tech_eng", "query": "Hebb 检索"}'}}]
    }
    fake_client = MagicMock()
    fake_client.__enter__.return_value = fake_client
    fake_client.__exit__.return_value = False
    fake_client.post.return_value = fake_resp

    seen_client_kwargs: list[dict[str, object]] = []

    def fake_client_cls(**kwargs: object) -> MagicMock:
        seen_client_kwargs.append(kwargs)
        return fake_client

    monkeypatch.setattr(observer, "_load_llm_endpoint", lambda: ("http://127.0.0.1:18080/v1", "qwen-4b", "local"))
    monkeypatch.setattr(observer.httpx, "Client", fake_client_cls)

    decision = observer.rewrite_query("ctx", "Hebb 检索")
    assert decision.status == "ok"
    assert seen_client_kwargs == [{"trust_env": False}]
    assert fake_client.post.call_args.kwargs["timeout"] == 20.0

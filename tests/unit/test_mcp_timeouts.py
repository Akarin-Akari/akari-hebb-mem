"""Unit tests ensuring MCP HTTP client uses explicit non-5s timeouts for local rerank."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from hebb.mcp import server as mcp_server


def test_http_client_default_timeout_exceeds_httpx_5s_default() -> None:
    client = mcp_server._http_client()
    try:
        assert client.timeout.read is not None
        assert client.timeout.read >= 30.0
    finally:
        # AsyncClient close isn't needed for a never-used client, but ensure clean config check.
        pass


@pytest.mark.asyncio
async def test_search_memory_uses_explicit_timeout_client(monkeypatch: pytest.MonkeyPatch) -> None:
    captured_timeouts: list[float] = []

    mock_resp = MagicMock()
    mock_resp.raise_for_status = MagicMock()
    mock_resp.json.return_value = {"results": []}

    mock_client = AsyncMock()
    mock_client.post = AsyncMock(return_value=mock_resp)
    mock_client.__aenter__.return_value = mock_client
    mock_client.__aexit__.return_value = None

    def fake_http_client(timeout: float = 60.0) -> AsyncMock:
        captured_timeouts.append(timeout)
        return mock_client

    monkeypatch.setattr(mcp_server, "_http_client", fake_http_client)
    monkeypatch.setattr(mcp_server, "_base_url", lambda: "http://127.0.0.1:8321")

    out = await mcp_server.search_memory("test query", top_k=3)
    assert captured_timeouts == [60.0]
    assert isinstance(out, str)


@pytest.mark.asyncio
async def test_search_memory_scopes_engineering_project(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    import json

    from hebb.config.tracking import project_key

    monkeypatch.setenv("HEBB_HOME", str(tmp_path))
    repo = tmp_path / "repo"
    denied = tmp_path / "denied"
    plain = tmp_path / "plain"
    (repo / ".git").mkdir(parents=True)
    (denied / ".git").mkdir(parents=True)
    plain.mkdir()
    (tmp_path / "hebb.json").write_text(json.dumps({"engineering_denylist": [str(denied)]}))

    payloads: list[dict] = []
    mock_resp = MagicMock()
    mock_resp.raise_for_status = MagicMock()
    mock_resp.json.return_value = {"results": []}

    async def fake_post(url: str, *, json: dict):
        payloads.append(json)
        return mock_resp

    mock_client = AsyncMock()
    mock_client.post = AsyncMock(side_effect=fake_post)
    mock_client.__aenter__.return_value = mock_client
    mock_client.__aexit__.return_value = None

    monkeypatch.setattr(mcp_server, "_http_client", lambda timeout=60.0: mock_client)
    monkeypatch.setattr(mcp_server, "_base_url", lambda: "http://127.0.0.1:8321")

    monkeypatch.chdir(repo)
    await mcp_server.search_memory("pytest failure", top_k=5)
    assert payloads[-1]["engineering_project"] == project_key(repo)

    monkeypatch.chdir(plain)
    await mcp_server.search_memory("pytest failure", top_k=5)
    assert "engineering_project" not in payloads[-1]

    await mcp_server.search_memory("pytest failure", top_k=5, cwd=str(repo))
    assert payloads[-1]["engineering_project"] == project_key(repo)

    monkeypatch.chdir(denied)
    await mcp_server.search_memory("pytest failure", top_k=5)
    assert "engineering_project" not in payloads[-1]

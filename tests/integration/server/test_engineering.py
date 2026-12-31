"""Replay Stop through real SQLite, search, and the Codex prompt hook."""

import json
import os
import sqlite3
import time
from contextlib import closing, contextmanager, nullcontext
from unittest.mock import patch

import httpx
import pytest
from click.testing import CliRunner
from fastapi.testclient import TestClient

from hebb.agents.consolidation_agent import ConsolidationAgent
from hebb.cli.commands.memory import memory_cmd
from hebb.integrations.claude_code import recall, stop
from hebb.integrations.codex import recall as codex
from hebb.server.app import create_app


class Embedder:
    dimension = 4

    async def embed_batch(self, texts):
        return [await self.embed(t) for t in texts]

    async def embed(self, text):
        return [1.0, 0.0, 0.0, 0.0] if "sqlite_vec" in text else [0.0, 1.0, 0.0, 0.0]


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.setenv("HEBB_HOME", str(tmp_path))
    monkeypatch.setenv("AHM_HOME", str(tmp_path / "ahm-home"))
    monkeypatch.setenv("AKARI_MEM_HOME", str(tmp_path / "akari-mem-home"))
    monkeypatch.setenv("AKARI_MEM_URL", "http://127.0.0.1:59999")
    monkeypatch.setenv("HEBB_AKARI_MEM_ENABLED", "0")
    monkeypatch.delenv("AKARI_MEM_DB_PATH", raising=False)
    monkeypatch.delenv("AKARI_MEM_DATA_DIR", raising=False)
    root = tmp_path / "a" / "repo"
    other = tmp_path / "b" / "repo"
    for p in (root, other):
        (p / ".git").mkdir(parents=True)
    config = {
        "engineering_project": str(root),
        "rerank_enabled": False,
        "observer_llm_model": "mlx-community/Qwen3.5-4B-MLX-4bit",
        "llm_model": "mlx-community/Qwen3.5-9B-MLX-4bit",
        "observer_llm_base_url": "http://127.0.0.1:18080/v1",
        "llm_base_url": "http://127.0.0.1:18080/v1",
    }
    (tmp_path / "hebb.json").write_text(json.dumps(config))
    records = [dict(type="user", message={"content": "Please fix the database dependency test failure"})]
    for i in range(4):
        edit = i == 2
        params = (
            {"file_path": str(root / "pyproject.toml"), "new_string": "def private_code(): pass"}
            if edit
            else {"command": "pytest tests/test_db.py"}
        )
        call = dict(type="tool_use", id=f"c{i}", name="Edit" if edit else "Bash", input=params)
        text = (
            "ModuleNotFoundError: No module named 'sqlite_vec'\nTOKEN=sampleSecret\n-----BEGIN PRIVATE KEY-----"
            if i < 2
            else "done"
            if edit
            else "3 passed"
        )
        out = dict(type="tool_result", tool_use_id=f"c{i}", is_error=i < 2, content=text)
        records.extend(
            [dict(type="assistant", message={"content": [call]}), dict(type="user", message={"content": [out]})]
        )
    records.append(dict(type="assistant", message={"content": [dict(type="text", text="已解决")]}))
    path = tmp_path / "session.jsonl"
    path.write_text("\n".join(map(json.dumps, records)))
    return dict(cwd=str(root), session_id="session1", transcript_path=str(path)), str(other)


@contextmanager
def service(hook):
    with (
        patch("hebb.server.app.create_embedder", return_value=Embedder()),
        TestClient(create_app(), base_url="http://127.0.0.1") as c,
        patch.object(c, "close"),
        patch.object(stop, "get_client", return_value=c),
        patch.object(stop, "read_hook_input", return_value=hook),
        patch.object(recall, "get_client", return_value=c),
    ):
        yield c


def recall_text(c, cwd, capsys, prompt="sqlite_vec database test failure"):
    with (
        patch.object(
            recall,
            "read_hook_input",
            return_value={"session_id": "fresh", "cwd": cwd, "prompt": prompt},
        ),
        patch.object(c, "post", wraps=c.post) as post,
    ):
        codex.handle_prompt()
        assert post.call_count == 1
    return capsys.readouterr().out


def wait_memory(c):
    for _ in range(1000):
        items = c.get("/api/v1/memories").json()["items"]
        if len(items) == 2:
            return next(m for m in items if m["source"] == "engineering")
        time.sleep(0.1 if os.getenv("HEBB_TEST_MLX") else 0.005)
    pytest.fail("No observation")


def test_smoke(project, tmp_path, capsys, caplog, monkeypatch):
    hook, other = project
    config = tmp_path / "hebb.json"
    cfg = json.loads(config.read_text())
    del cfg["engineering_project"]
    config.write_text(json.dumps(cfg))
    requests = []

    async def respond(self, url, **kwargs):
        requests.append(kwargs["json"])
        return httpx.Response(
            200, request=httpx.Request("POST", url), json={"choices": [{"message": {"content": '{"ids":[0,1,2,3]}'}}]}
        )

    if not os.getenv("HEBB_TEST_MLX"):
        monkeypatch.setattr(httpx.AsyncClient, "post", respond)
    with service(hook) as c:
        stop.handle()
        stop.handle()
        memory = wait_memory(c)
        assert memory["metadata"]["verification"] == "passed"
        assert memory["content"].count("ModuleNotFoundError") == 2
        state = c.app.state
        agent = ConsolidationAgent(
            None, None, state.memory_store, state.partition_store, state.knowledge_graph, state.embedder, state.settings
        )
        for phase in ("mem_engineering_pending", "mem_engineering"):
            text = recall_text(c, hook["cwd"], capsys)
            assert all(t in text for t in (phase, "sqlite_vec", "pyproject.toml", "passed=3", "已通过")), text
            assert "sqlite_vec" not in recall_text(c, other, capsys)
            assert "sqlite_vec" not in recall_text(c, hook["cwd"], capsys, "日记 这次 sqlite_vec 报错让我很难过")
            assert "sqlite_vec" not in recall_text(c, hook["cwd"], capsys, "recent context and user preferences")
            with monkeypatch.context() as local:
                local.chdir(hook["cwd"])
                result = CliRunner().invoke(memory_cmd, ["history", "pyproject.toml", "--session", "session1"])
                assert "sqlite_vec" in result.output, result.exception
                local.chdir(other)
                assert not CliRunner().invoke(memory_cmd, ["history", "pyproject.toml"]).output
            if phase == "mem_engineering_pending":
                results = c.portal.call(agent.consolidate_batch, 1, "mem_engineering_pending")
                assert len(results) == 1 and results[0].success
                assert results[0].target_partition == "mem_engineering"
        config.write_text(json.dumps({**cfg, "engineering_denylist": [hook["cwd"]]}))
        assert "sqlite_vec" not in recall_text(c, hook["cwd"], capsys)
        assert c.get("/api/v1/memories").json()["total"] == 2
        data = (
            str(requests)
            + caplog.text
            + c.get("/api/v1/memories").text
            + str((tmp_path / "engineering.sqlite3").read_bytes())
        )
        for value in ("sampleSecret", "PRIVATE KEY", "private_code"):
            assert value not in data
        if requests:
            assert len(requests) == 2


def test_restart(project, tmp_path, monkeypatch):
    hook, _ = project
    config = tmp_path / "hebb.json"
    config.write_text(json.dumps({**json.loads(config.read_text()), "engineering_mode": "denylist", "engineering_project": ""}))
    path = tmp_path / "engineering.sqlite3"
    with patch("hebb.server.engineering.EngineeringQueue._start"), service(hook) as c:
        stop.handle()
        assert c.get("/api/v1/memories").json()["total"] == 1
        q = c.app.state.engineering_queue
        with patch("hebb.server.engineering.select_evidence", side_effect=TimeoutError):
            for i in range(3):
                assert c.portal.call(q.process_one)
                with closing(sqlite3.connect(path)) as db, db:
                    db.execute("UPDATE jobs SET due=0")
            assert not c.portal.call(q.process_one)
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("UPDATE jobs SET attempts=0")
    with patch("hebb.server.engineering.select_evidence", return_value=[0]), service(hook) as c:
        assert wait_memory(c)["metadata"]["turn"] == 0


@pytest.mark.skipif(not os.getenv("HEBB_TEST_PERF"), reason="Opt-in local latency comparison")
@pytest.mark.parametrize("seeded", [False, True])
def test_latency(project, tmp_path, capsys, seeded):
    import asyncio

    async def select(*args):
        if seeded:
            await asyncio.sleep(0.05)
        return [0, 1, 2, 3]

    hook, _ = project
    config = tmp_path / "hebb.json"
    original = json.loads(config.read_text())
    timings = []
    for enabled in (False, True):
        home = tmp_path / str(enabled)
        home.mkdir()
        (home / "hebb.json").write_text(json.dumps({**original, "engineering_project": hook["cwd"] if enabled else ""}))
        with (
            patch.dict(os.environ, HEBB_HOME=str(home)),
            (
                nullcontext()
                if os.getenv("HEBB_TEST_MLX")
                else patch("hebb.server.engineering.select_evidence", side_effect=select)
            ),
            service(hook) as c,
        ):
            if seeded:
                payload = [
                    {
                        "content": f"sqlite_vec database test failure in tests/test_db_{i}.py",
                        "metadata": {"session_id": f"seed{i}"},
                    }
                    for i in range(120)
                ]
                assert c.post("/api/v1/memories/batch", json=payload).status_code == 201
            times = [[], []]
            for i in range(100):
                hook["session_id"] = str(i)
                start = time.perf_counter()
                stop.handle()
                mid = time.perf_counter()
                recall_text(c, hook["cwd"], capsys)
                times[0].append((mid - start) * 1000)
                times[1].append((time.perf_counter() - mid) * 1000)
            timings.append([round(sorted(t)[94], 2) for t in times])
            assert c.get("/api/v1/memories").json()["total"] >= 100
    with capsys.disabled():
        print("P95 ms (Stop, recall), off/on", timings, "seeded", seeded)


def test_disable_and_resume(project, tmp_path):
    hook, _ = project
    config = tmp_path / "hebb.json"
    original = config.read_text()
    with patch("hebb.server.engineering.EngineeringQueue._start"), service(hook) as c:
        stop.handle()
        queue = c.app.state.engineering_queue
        config.write_text(json.dumps({**json.loads(original), "engineering_project": ""}))
        hook["session_id"] = "off"
        stop.handle()
        assert not c.portal.call(queue.process_one)
        assert c.get("/api/v1/memories").json()["total"] == 2
        with closing(sqlite3.connect(queue.path)) as db:
            assert db.execute("SELECT count(*) FROM jobs").fetchone()[0] == 1
        config.write_text(original)
    with patch("hebb.server.engineering.select_evidence", return_value=[0]), service(hook) as c:
        for _ in range(100):
            items = c.get("/api/v1/memories").json()["items"]
            if len(items) == 3:
                break
            time.sleep(0.01)
        assert [m["metadata"]["session_id"] for m in items if m["source"] == "engineering"] == ["session1"]


@pytest.mark.parametrize("mode", ["allowlist", "denylist"])
def test_repository_filters_and_cross_workspace_capture(project, tmp_path, mode):
    from hebb.integrations.engineering import project_key, scope

    hook, other = project
    config = tmp_path / "hebb.json"
    original = json.loads(config.read_text())
    a, b = tmp_path / "a/repo", tmp_path / "b/repo"
    personal = tmp_path / "personal"
    (personal / ".git").mkdir(parents=True)
    (a / "vendor/.git").mkdir(parents=True)
    (a / "alias").symlink_to(personal, target_is_directory=True)
    hook["cwd"] = str(personal)
    raw = [dict(type="user", message={"content": "fix test failures across projects"})]
    for i, path in enumerate([a / "a.py", b / "b.py", personal / "diary.md", a / "vendor/n.py", a / "alias/x.py"]):
        call = dict(type="tool_use", id=str(i), name="Edit", input={"file_path": str(path)})
        out = dict(type="tool_result", tool_use_id=str(i), content="ok")
        raw.extend([dict(type="assistant", message={"content": [call]}), dict(type="user", message={"content": [out]})])
    raw.append(dict(type="assistant", message={"content": "finished"}))
    (tmp_path / "session.jsonl").write_text("\n".join(map(json.dumps, raw)))
    cfg = {**original, "engineering_allowlist": [str(a), other, str(personal)], "engineering_denylist": [str(personal)]}
    cfg["engineering_mode"] = mode
    if mode == "denylist":
        cfg["engineering_allowlist"] = []
        cfg["engineering_denylist"].append(str(a / "vendor"))
    config.write_text(json.dumps(cfg))
    with patch("hebb.server.engineering.EngineeringQueue._start"), service(hook) as c:
        assert not scope(str(personal))
        stop.handle()
        q = c.app.state.engineering_queue
        with closing(sqlite3.connect(q.path)) as db:
            rows = {k: json.loads(v) for k, v in db.execute("SELECT project,payload FROM jobs")}
        assert set(rows) == {project_key(a), project_key(b)}
        assert [e["path"] for e in rows[project_key(a)]["events"]] == ["a.py"]
        assert [e["path"] for e in rows[project_key(b)]["events"]] == ["b.py"]
        config.write_text(json.dumps({**cfg, "engineering_denylist": [str(personal), str(a.parent)]}))
        with patch("hebb.server.engineering.select_evidence", return_value=[0]):
            assert c.portal.call(q.process_one)
            assert not c.portal.call(q.process_one)
        items = c.get("/api/v1/memories").json()["items"]
        assert [m["metadata"]["engineering_project"] for m in items if m["source"] == "engineering"] == [project_key(b)]


@pytest.mark.asyncio
async def test_mcp_search_memory_returns_engineering_memories(project, tmp_path, monkeypatch):
    from hebb.mcp import server as mcp_server

    hook, other = project
    config = tmp_path / "hebb.json"
    cfg = json.loads(config.read_text())
    del cfg["engineering_project"]
    config.write_text(json.dumps(cfg))

    async def respond(self, url, **kwargs):
        return httpx.Response(
            200, request=httpx.Request("POST", url), json={"choices": [{"message": {"content": '{"ids":[0,1,2,3]}'}}]}
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", respond)
    with service(hook) as c:
        stop.handle()
        wait_memory(c)

        class _BridgeClient:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return None

            async def post(self, url: str, *, json: dict):
                path = url.split("http://127.0.0.1", 1)[-1]
                return c.post(path, json=json)

        monkeypatch.setattr(mcp_server, "_http_client", lambda timeout=60.0: _BridgeClient())
        monkeypatch.setattr(mcp_server, "_base_url", lambda: "http://127.0.0.1")

        monkeypatch.chdir(hook["cwd"])
        in_repo = await mcp_server.search_memory("sqlite_vec database test failure", top_k=5)
        assert "mem_engineering_pending" in in_repo
        assert "sqlite_vec" in in_repo and "pyproject.toml" in in_repo

        monkeypatch.chdir(other)
        in_other = await mcp_server.search_memory("sqlite_vec database test failure", top_k=5)
        assert "mem_engineering_pending" not in in_other

        explicit = await mcp_server.search_memory("sqlite_vec database test failure", top_k=5, cwd=hook["cwd"])
        assert "mem_engineering_pending" in explicit and "sqlite_vec" in explicit

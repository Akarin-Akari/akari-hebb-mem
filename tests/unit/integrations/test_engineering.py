"""Engineering evidence replay contracts."""

import json

import pytest

from hebb.integrations.engineering import collect, verification


def call(key, cmd="pytest tests/test_db.py"):
    return dict(type="tool_use", name="Bash", id=key, input={"command": cmd})


def result(key, output="1 passed", failed=False):
    return dict(type="tool_result", tool_use_id=key, content=output, is_error=failed)


def replay(root, *blocks):
    return collect("claude", [{"message": {"content": list(blocks)}}], root, root)


def failure():
    return result(
        "a", "TOKEN=sampleSecret\n-----BEGIN PRIVATE KEY-----\nModuleNotFoundError: No module named 'sqlite_vec'", True
    )


@pytest.mark.parametrize(
    "last,state", [([], "unverified"), ([result("c", "1 failed", True)], "failed"), ([result("c")], "passed")]
)
def test_retest(tmp_path, last, state):
    edit = dict(
        type="tool_use", id="b", name="Edit", input={"file_path": "pyproject.toml", "new_string": "sampleSecret"}
    )
    events = replay(tmp_path, call("a"), failure(), edit, result("b", "sampleSecret"), call("c"), *last)
    assert verification(events) == state
    data = json.dumps(events)
    assert "sampleSecret" not in data and "PRIVATE" not in data
    assert "sqlite_vec" in data and "pyproject.toml" in data


def test_ambiguous(tmp_path):
    edit = dict(type="tool_use", id="b", name="Write", input={"file_path": "db.py"})
    for cmd in (
        "pytest tests/other.py",
        "pytest tests/test_db.py -k subset",
        "pytest tests/test_db.py && echo sampleSecret",
    ):
        assert (
            verification(replay(tmp_path, call("a"), failure(), edit, result("b"), call("c", cmd), result("c")))
            != "passed"
        )
    assert verification(replay(tmp_path, call("a"), edit, call("c"), result("c"), failure(), result("b"))) != "passed"
    assert verification(replay(tmp_path, call("a"), failure(), call("a"), result("a"))) != "passed"


def test_other_hosts(tmp_path):
    records = [
        dict(type="response_item", payload=p)
        for p in [
            dict(
                type="function_call",
                call_id="x",
                name="exec_command",
                arguments=json.dumps({"cmd": "pytest tests/test_db.py"}),
            ),
            dict(type="function_call_output", call_id="x", output="Process exited with code 1\n1 failed"),
        ]
    ]
    assert verification(collect("codex", records, tmp_path, tmp_path)) == "failed"
    ag = [
        dict(
            type="PLANNER_RESPONSE",
            tool_calls=[dict(id="r", name="view_file", args={"AbsolutePath": str(tmp_path / "db.py")})],
        ),
        dict(type="TOOL_RESULT", tool_call_id="r", content="sampleSecret"),
    ]
    assert collect("antigravity", ag, tmp_path, tmp_path)[0]["path"] == "db.py"


def test_antigravity_new_file_tools_and_generic_transcript(tmp_path):
    from hebb.integrations.engineering import validate_events

    # Explicit id + TOOL_RESULT with new Antigravity tool names and Path arg
    explicit = [
        dict(
            type="PLANNER_RESPONSE",
            tool_calls=[
                dict(id="r1", name="read_file", args={"Path": str(tmp_path / "src/a.py")}),
                dict(id="w1", name="write_file", args={"Path": str(tmp_path / "src/b.py")}),
                dict(id="e1", name="edit_file", args={"Path": str(tmp_path / "src/a.py")}),
            ],
        ),
        dict(type="TOOL_RESULT", tool_call_id="r1", content="TOKEN=sampleSecret"),
        dict(type="TOOL_RESULT", tool_call_id="w1", content="ok"),
        dict(type="TOOL_RESULT", tool_call_id="e1", content="ok"),
    ]
    explicit_events = collect("antigravity", explicit, tmp_path, tmp_path)
    assert [(e["op"], e["path"], e["state"]) for e in explicit_events] == [
        ("read", "src/a.py", "ok"),
        ("write", "src/b.py", "ok"),
        ("edit", "src/a.py", "ok"),
    ]
    assert "sampleSecret" not in json.dumps(explicit_events)
    assert validate_events(explicit_events)

    # Real Antigravity transcript.jsonl shape: id-less tool_calls paired with sequential GENERIC entries
    # and JSON-encoded string values inside args (e.g. '"path/to/file"').
    generic = [
        dict(
            type="PLANNER_RESPONSE",
            tool_calls=[
                dict(name="update_focus", args={"focus": json.dumps("reading")}),
                dict(name="read_file", args={"Path": json.dumps(str(tmp_path / "db.py"))}),
                dict(name="run_command", args={"CommandLine": json.dumps("pytest tests/test_db.py")}),
            ],
        ),
        dict(type="GENERIC", status="DONE", content="OK"),
        dict(type="GENERIC", status="DONE", content="TOKEN=sampleSecret\nModuleNotFoundError: No module named 'fake'"),
        dict(
            type="GENERIC",
            status="DONE",
            exit_code=1,
            content="Command exited with code 1.\nModuleNotFoundError: No module named 'sqlite_vec'\n1 failed",
        ),
        dict(
            type="PLANNER_RESPONSE",
            tool_calls=[
                dict(name="edit_file", args={"Path": json.dumps(str(tmp_path / "pyproject.toml"))}),
                dict(name="write_file", args={"Path": json.dumps(str(tmp_path / "notes.py"))}),
            ],
        ),
        dict(type="GENERIC", status="DONE", content="Applied 1 edit"),
        dict(type="GENERIC", status="DONE", content="Wrote file"),
        dict(
            type="PLANNER_RESPONSE",
            tool_calls=[dict(name="run_command", args={"CommandLine": json.dumps("pytest tests/test_db.py")})],
        ),
        dict(type="GENERIC", status="DONE", exit_code=0, content="Command exited with code 0.\n2 passed"),
    ]
    events = collect("antigravity", generic, tmp_path, tmp_path)
    assert [(e["op"], e["state"]) for e in events] == [
        ("read", "ok"),
        ("test", "failed"),
        ("edit", "ok"),
        ("write", "ok"),
        ("test", "ok"),
    ]
    assert events[0]["path"] == "db.py"
    assert events[1]["module"] == "sqlite_vec"
    assert events[2]["path"] == "pyproject.toml"
    assert events[3]["path"] == "notes.py"
    assert verification(events) == "passed"
    assert "sampleSecret" not in json.dumps(events)
    assert "fake" not in json.dumps(events)
    assert validate_events(events)

    # Failed GENERIC status marks edit as failed
    failed_edit = [
        dict(type="PLANNER_RESPONSE", tool_calls=[dict(name="edit_file", args={"Path": str(tmp_path / "db.py")})]),
        dict(type="GENERIC", status="ERROR", content="Target not found"),
    ]
    assert collect("antigravity", failed_edit, tmp_path, tmp_path)[0]["state"] == "failed"


def test_noise_and_secret_arguments(tmp_path):
    read = dict(type="tool_use", name="Read", input={"file_path": "src/db.py"})
    events = replay(
        tmp_path,
        dict(read, id="r"),
        result("r", "ModuleNotFoundError: No module named 'sourcecode'"),
        dict(read, id="r2"),
        dict(read, id="r3", input={"file_path": "../outside.py"}),
        call("d", "ls"),
        call("e", "pytest --token sampleSecret"),
        result("e", "1 failed", True),
    )
    assert len(events) == 2
    assert events[0]["path"] == "src/db.py"
    assert "sourcecode" not in str(events) and "sampleSecret" not in str(events)


async def test_local_and_reference_guard(monkeypatch):
    import httpx

    from hebb.agents.engineering import select_evidence
    from hebb.config.settings import Settings

    model = Settings(observer_llm_model="4b", observer_llm_base_url="https://example.com")
    events = [dict(op="install", state="ok", id="a", start=0, end=1)]

    async def invalid(self, url, **kwargs):
        assert url.host == "127.0.0.1"
        return httpx.Response(
            200, request=httpx.Request("POST", url), json={"choices": [{"message": {"content": '{"ids":[9]}'}}]}
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", invalid)
    with pytest.raises(ValueError, match="Local"):
        await select_evidence(model, events)
    model.observer_llm_base_url = "http://127.0.0.1"
    with pytest.raises(ValueError, match="references"):
        await select_evidence(model, events)
    with pytest.raises(ValueError):
        await select_evidence(model, [dict(events[0], output="sampleSecret")])


def test_concurrent_results_match_only_their_calls(tmp_path):
    events = replay(tmp_path, call("a"), call("b", "pytest tests/test_other.py"), result("b"), failure())
    assert [e["state"] for e in events] == ["failed", "ok"]
    assert events[0]["module"] == "sqlite_vec"
    assert "module" not in events[1]
    assert verification(events) == "failed"


def test_codex_patch(tmp_path):
    records = [
        {
            "type": "response_item",
            "payload": {
                "type": "custom_tool_call",
                "name": "apply_patch",
                "input": "*** Begin Patch\n*** Update File: db.py\n+private_code\n*** End Patch",
                "call_id": "c",
            },
        },
        {
            "type": "response_item",
            "payload": {
                "type": "custom_tool_call_output",
                "call_id": "c",
                "output": json.dumps({"metadata": {"exit_code": 0}, "output": "private_code"}),
            },
        },
    ]
    events = collect("codex", records, tmp_path, tmp_path)
    assert events[0]["paths"] == ["db.py"]
    assert "private_code" not in str(events)
    assert verification(events) == "unverified"


def test_codex_wrapped_exec(tmp_path):
    payload = dict(type="custom_tool_call", name="exec", call_id="tool-1",
                   input='text(await tools.exec_command({cmd:"pytest tests/test_db.py"}))')
    output = json.dumps({"exit_code": 1, "output": "1 failed\nTOKEN=sampleSecret"})
    result = dict(type="custom_tool_call_output", call_id="tool-1",
                  output=[{"type": "input_text", "text": "Script completed"},
                          {"type": "input_text", "text": output}])
    records = [dict(type="response_item", payload=item) for item in (payload, result)]
    events = collect("codex", records, tmp_path, tmp_path)
    assert verification(events) == "failed"
    assert events[0]["exit"] == 1 and events[0]["target"] == "pytest tests/test_db.py"
    assert "sampleSecret" not in str(events)
    for code in ['text(await tools.exec_command({cmd:dynamic}))', payload["input"] * 2,
                 'text(await tools.exec_command({cmd:"pwd"}))']:
        payload["input"] = code
        assert not collect("codex", records, tmp_path, tmp_path)


def test_repository_policy_cli_and_routing(tmp_path, monkeypatch):
    from hebb.config.loader import update_config_field
    from hebb.integrations.engineering import observe, project_key, scope

    monkeypatch.setenv("HEBB_HOME", str(tmp_path))
    config = tmp_path / "hebb.json"
    a, b, notes = (tmp_path / name for name in ("project A", "b", "notes"))
    for root in (a, b, notes):
        (root / ".git").mkdir(parents=True)
    config.write_text(json.dumps({"engineering_project": str(notes)}))
    update_config_field("engineering_allowlist", json.dumps([str(a), str(b)]))
    update_config_field("engineering_denylist", json.dumps([str(notes)]))
    assert not scope(str(notes))
    assert scope(str(a))["engineering_project"] == project_key(a)
    assert scope(str(b))["engineering_project"] == project_key(b)
    records = []
    for i, args in enumerate([{"cmd": "pytest", "workdir": str(a)}, {"cmd": f'cd "{b}" && pytest'},
                              {"cmd": "pytest"}, {"cmd": "cd $UNKNOWN && pytest", "cwd": str(b)}]):
        records.append(dict(type="response_item", payload=dict(
            type="function_call", name="exec_command", call_id=str(i), arguments=json.dumps(args))))
    result = observe("codex", records, *scope(str(notes), capture=True)["engineering_scope"])
    assert {x["project"]: [v["id"] for v in x["events"]] for x in result["batches"]} == {
        project_key(a): ["0"], project_key(b): ["1"]
    }
    update_config_field("engineering_allowlist", "[]")
    assert not scope(str(notes), capture=True)
    with pytest.raises(ValueError):
        update_config_field("engineering_allowlist", '["relative"]')
    assert json.loads(config.read_text())["engineering_allowlist"] == []


def test_default_tracking_and_exclusions(tmp_path, monkeypatch):
    from hebb.config.loader import update_config_field
    from hebb.integrations.engineering import observe, project_key, scope

    monkeypatch.setenv("HEBB_HOME", str(tmp_path))
    notes, a, b = (tmp_path / n for n in ("private-notes", "new", "new/nested"))
    for p in (notes, a, b, notes / "child"):
        (p / ".git").mkdir(parents=True)
    (a / "alias").symlink_to(notes, target_is_directory=True)
    (tmp_path / "hebb.json").write_text(json.dumps({"engineering_denylist": [str(notes)]}))
    linked = tmp_path / "linked"
    linked.mkdir()
    for owner in (notes, a):
        directory = owner / ".git/worktrees/linked"
        directory.mkdir(parents=True)
        (linked / ".git").write_text(f"gitdir: {directory}\n")
        assert bool(scope(str(linked))) == (owner == a)
    assert scope(str(a)) == {"engineering_project": project_key(a)}
    assert not any(scope(str(p)) for p in (notes, notes / "child", a / "alias", tmp_path))
    patch = "*** Begin Patch\n" + "".join(f"*** Update File: {p}/x.py\n" for p in (a, b, a / "alias", tmp_path))
    records = [dict(type="response_item", payload=dict(
        type="custom_tool_call", name="apply_patch", call_id="p", input=patch))]
    result = observe("codex", records, *scope(str(notes), capture=True)["engineering_scope"])
    assert {x["project"] for x in result["batches"]} == {project_key(a), project_key(b)}
    assert "private-notes" not in str(result)
    update_config_field("engineering_mode", "disabled")
    assert not scope(str(a), capture=True) and not scope(str(a))
    with pytest.raises(ValueError):
        update_config_field("engineering_mode", "oops")

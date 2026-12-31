"""Repository-scoped, turn-local engineering evidence shared by Stop hooks."""

from __future__ import annotations

import hashlib
import json
import re
from collections import deque
from pathlib import Path
from typing import Any

from hebb.config.tracking import RepositoryPolicy, git_root, project_key

Event = dict[str, Any]
CaptureScope = tuple[RepositoryPolicy, Path]
_FILES = {
    "Read": "read",
    "view_file": "read",
    "read_file": "read",
    "Edit": "edit",
    "MultiEdit": "edit",
    "edit_file": "edit",
    "Write": "write",
    "write_to_file": "write",
    "write_file": "write",
    "replace_file_content": "edit",
    "multi_replace_file_content": "edit",
}
_SECRET = re.compile(
    r"(?i)(?:sk-|gh[pousr]_|github_pat_|AKIA|glpat-|xox[baprs]-|password|secret|private.key|api.key|token=|\.env\b|\.pem\b|[a-z0-9]{40,})"
)
_ERROR = re.compile(
    r"\b(ModuleNotFoundError|ImportError|AssertionError|TypeError|ValueError|SyntaxError|FileNotFoundError|PermissionError|RuntimeError|TimeoutError|KeyError|NameError|AttributeError|ConnectionError)\b"
)
_TEST = re.compile(
    r"(?:(?:uv run |poetry run )?(?:python3? -m )?pytest|cargo test|go test|npm test|vitest|jest|python3? -m unittest)(?: [\w./:@-]+)*"
)
_PATH = re.compile(r"[\w.-]+(?:/[\w.-]+)*")
_ID = re.compile(r"[\w.:-]{1,128}")


def scope(cwd: str | None, *, capture: bool = False) -> dict[str, Any]:
    """Recall by current repository. Capture by actual operation paths, even from a personal cwd."""
    from hebb.config.loader import find_config_file, load_settings

    try:
        if not cwd or not Path(cwd).is_absolute():
            return {}
        here = Path(cwd).resolve()
        config = find_config_file()
        if not config:
            return {}
        policy = RepositoryPolicy(load_settings(config))
        if capture:
            return {"engineering_scope": (policy, here)} if policy.enabled else {}
        root = policy.resolve(here)
        return {"engineering_project": project_key(root)} if root else {}
    except (OSError, ValueError, RuntimeError, TypeError, AttributeError):
        return {}


def observe(host: str, records: list[Event], policy: RepositoryPolicy, cwd: Path) -> Event:
    """Split one turn by repository without duplicating the conversation."""
    batches: list[Event] = [
        {"project": project_key(root), "root": str(root), "events": events}
        for root, events in _grouped(host, records, policy, cwd).items()
    ]
    if not batches:
        return {}
    origin = git_root(cwd)
    if len(batches) == 1 and origin and batches[0]["project"] == project_key(origin):
        return batches[0]
    group = hashlib.sha256("|".join(sorted(b["project"] for b in batches)).encode()).hexdigest()
    return {"project": group, "batches": batches}


def _blocks(host: str, records: list[Event]):
    pending: deque[str] = deque()
    for rec_idx, item in enumerate(records):
        kind = item.get("type")
        if host == "claude":
            blocks = item.get("message", {}).get("content", [])
            if isinstance(blocks, list):
                for b in blocks:
                    if isinstance(b, dict) and b.get("type") in ("tool_use", "tool_result"):
                        yield b.get("id") if b["type"] == "tool_use" else b.get("tool_use_id"), b
        elif host == "codex" and kind == "response_item":
            b = item.get("payload")
            if isinstance(b, dict) and b.get("type") in (
                "function_call",
                "custom_tool_call",
                "function_call_output",
                "custom_tool_call_output",
            ):
                yield b.get("call_id"), b
        elif host == "antigravity":
            if kind == "PLANNER_RESPONSE":
                pending.clear()
                for pos, b in enumerate(item.get("tool_calls") or []):
                    if isinstance(b, dict):
                        explicit = b.get("id") or b.get("tool_call_id")
                        if explicit:
                            yield explicit, b
                        else:
                            key = f"ag:{rec_idx}:{pos}"
                            pending.append(key)
                            yield key, b
            elif kind == "TOOL_RESULT":
                yield item.get("tool_call_id"), item
            elif kind == "GENERIC" and pending:
                yield pending.popleft(), item


def _relative(value: str, root: Path, cwd: Path) -> str | None:
    try:
        path = (cwd / value).resolve()
        if not path.is_relative_to(root) or ((root / ".git").exists() and git_root(path) != root):
            return None
        name = path.relative_to(root).as_posix()
        if name != "." and len(name) <= 180 and _PATH.fullmatch(name) and not _SECRET.search(name):
            return name
    except (ValueError, OSError, RuntimeError):
        pass
    return None


def _safe_target(cmd: str) -> bool:
    if len(cmd) > 240 or not _TEST.fullmatch(cmd) or _SECRET.search(cmd):
        return False
    # Reject arbitrary option values, absolute paths and shell expressions.
    for token in cmd.split():
        if token.startswith("-") and token not in {
            "-q",
            "-qq",
            "-v",
            "-vv",
            "-x",
            "-s",
            "-m",
            "--quiet",
            "--verbose",
            "--disable-warnings",
        }:
            return False
        if token.startswith("/") or ".." in token or "@" in token or ":" in token.replace("::", ""):
            return False
    return True


def _codex_exec(block: Event, result: Event) -> tuple[Event, Event]:
    """Unwrap a single static tool call. Never execute or interpolate transcript code."""
    code = block.get("input")
    if not isinstance(code, str) or len(code) > 32000:
        return {}, {}
    match = re.fullmatch(r"\s*text\(await tools\.(exec_command|apply_patch)\((.*)\)\)\s*;?\s*", code, re.S)
    if not match:
        return {}, {}
    name, literal = match.groups()
    if name == "exec_command":
        literal = re.sub(r"([{,]\s*)(cmd|workdir|yield_time_ms|max_output_tokens)\s*:", r'\1"\2":', literal)
    try:
        args = json.loads(literal)
    except (ValueError, RecursionError):
        return {}, {}
    if name == "exec_command" and not isinstance(args, dict):
        return {}, {}
    if name == "apply_patch" and not isinstance(args, str):
        return {}, {}
    output = result.get("output")
    if isinstance(output, list):
        parts = [p.get("text") for p in output if isinstance(p, dict) and p.get("type") == "input_text"]
        output = parts[-1] if len(parts) in (1, 2) else ""
    return {"name": name, "arguments": args}, {"output": output}


def _unwrap_str(value: Any) -> Any:
    if isinstance(value, str) and len(value) >= 2 and value[0] == '"' and value[-1] == '"':
        try:
            decoded = json.loads(value)
        except ValueError:
            return value
        if isinstance(decoded, str):
            return decoded
    return value


def _actions(block: Event, scope: Path | RepositoryPolicy, cwd: Path) -> dict[Path, Event]:
    def target(path: Path) -> Path | None:
        return scope if isinstance(scope, Path) else scope.resolve(path)

    name = block.get("name")
    args = block.get("arguments", block.get("input", block.get("args", {})))
    if name == "apply_patch" and isinstance(args, str) and args.startswith("*** Begin Patch"):
        paths = re.findall(r"(?m)^\*\*\* (?:Update|Add|Delete) File: (.+)$", args)
        edits: dict[Path, Event] = {}
        for value in paths:
            root = target(cwd / value)
            if root and (path := _relative(value, root, cwd)):
                local = edits.setdefault(root, {"op": "edit", "paths": []})["paths"]
                if len(local) < 12:
                    local.append(path)
        return edits
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            return {}
    if not isinstance(args, dict):
        return {}
    directory = _unwrap_str(args.get("workdir") or args.get("cwd") or args.get("Cwd") or ".")
    if not isinstance(directory, str):
        return {}
    cwd = (cwd / directory).resolve()
    if name in _FILES:
        value = _unwrap_str(
            args.get("file_path") or args.get("AbsolutePath") or args.get("TargetFile") or args.get("Path")
        )
        if isinstance(value, str) and value and (root := target(cwd / value)):
            if path := _relative(value, root, cwd):
                return {root: {"op": _FILES[name], "path": path}}
        return {}
    if name not in ("Bash", "exec_command", "shell_command", "run_command", "shell"):
        return {}
    cmd = _unwrap_str(args.get("cmd") or args.get("command") or args.get("CommandLine"))
    if isinstance(cmd, list):
        cmd = cmd[-1] if len(cmd) == 3 and cmd[1] in ("-c", "-lc") else " ".join(cmd)
    if not isinstance(cmd, str):
        return {}
    cmd = cmd.strip()
    # Accept a literal cd prefix only. Never infer a destination from arbitrary shell programs.
    prefix = re.fullmatch(r"""cd\s+(?:"([^"$`]+)"|'([^']+)'|([\w./-]+))\s*(?:&&|;)\s*(.+)""", cmd)
    if prefix:
        cwd = (cwd / (prefix[1] or prefix[2] or prefix[3])).resolve()
        cmd = prefix[4].strip()
    root = target(cwd)
    if not root or not cwd.is_relative_to(root) or ((root / ".git").exists() and git_root(cwd) != root):
        return {}
    if re.search(r"(?:^|[;&|\s])(?:cd|pushd|popd)\s", cmd) or "\n" in cmd:
        return {}
    if re.fullmatch(r"(?:ls|pwd|tree|dir|find)(?: .*|)", cmd):
        return {}
    if re.fullmatch(r"(?:uv (?:pip install|add)|pip3? install|npm (?:i|install)|poetry add)(?: [\w.-]+)+", cmd):
        return {root: {"op": "install"}}
    if _safe_target(cmd):
        where = cwd
        workdir = "." if where == root else _relative(str(where), root, cwd)
        if workdir:
            return {root: {"op": "test", "target": cmd, "dir": workdir}}
    return {root: {"op": "shell"}}


def _outcome(block: Event, op: str) -> Event:
    output = block.get("output", block.get("content", ""))
    if isinstance(output, list):
        output = "\n".join(str(b.get("text", "")) for b in output if isinstance(b, dict))
    if isinstance(output, str) and output.startswith("{"):
        try:
            output = json.loads(output)
        except ValueError:
            pass
    code = block.get("exit_code")
    if isinstance(output, dict):
        code = output.get("metadata", {}).get("exit_code", output.get("exit_code", code))
        output = output.get("output", "")
    text = str(output)
    status_failed = block.get("type") == "GENERIC" and str(block.get("status") or "").upper() in (
        "ERROR",
        "FAILED",
        "CANCELED",
    )
    if op == "read" and block.get("is_error") is not True and not status_failed:
        # A file body can itself contain test logs, source, and credentials.
        text = ""
    if len(text) > 50000:
        text = text[:2000] + "\n" + text[-48000:]
    event: Event = {}
    match = re.search(r"(?im)^(?:(?:Process|Command) exited with code |Exit code:? )(-?\d{1,6})\.?\s*$", text)
    if match:
        code = int(match[1])
    if type(code) is int:
        event["exit"] = code
    error = _ERROR.search(text)
    if error:
        event["error"] = error[1]
        module = re.search(r"No module named ['\"]([a-zA-Z_]\w{0,39}(?:\.\w{1,32})?)['\"]", text)
        if module and not _SECRET.search(module[1]):
            event["module"] = module[1]
    for count, label in re.findall(r"\b(\d{1,7}) (passed|failed|errors?)\b", text):
        event["error_count" if label.startswith("error") else label] = int(count)
    failed = (
        block.get("is_error") is True
        or status_failed
        or code
        or error
        or event.get("failed")
        or event.get("error_count")
    )
    success = code == 0 or block.get("is_error") is False or event.get("passed")
    if (
        block.get("type") in ("tool_result", "TOOL_RESULT", "GENERIC")
        and block.get("content")
        and op in ("read", "edit", "write")
    ):
        success = True
    event["state"] = "failed" if failed else "ok" if success else "unknown"
    return event


def collect(host: str, records: list[Event], root: Path, cwd: Path) -> list[Event]:
    """Pair by ID within a single human turn. Never persist raw arguments or output.

    Args:
        host: Transcript dialect.
        records: Current turn only.
        root: Canonical repository root.
        cwd: Hook working directory.
    Returns:
        Sanitized calls in invocation order with separate completion positions.
    Raises:
        No parsing errors. Malformed evidence is omitted.
    """
    return _grouped(host, records, root, cwd).get(root, [])


def _grouped(host: str, records: list[Event], scope: Path | RepositoryPolicy, cwd: Path) -> dict[Path, list[Event]]:
    """Pair calls once and keep read deduplication and event limits per repository."""
    calls: dict[str, tuple[int, Event]] = {}
    results: dict[str, tuple[int, Event]] = {}
    ambiguous = set()
    try:
        for index, (key, b) in enumerate(_blocks(host, records)):
            if not isinstance(key, str) or not _ID.fullmatch(key) or _SECRET.search(key):
                continue
            bucket = (
                results
                if b.get("type")
                in ("tool_result", "TOOL_RESULT", "GENERIC", "function_call_output", "custom_tool_call_output")
                else calls
            )
            if key in bucket:
                ambiguous.add(key)
            bucket[key] = (index, b)
        grouped: dict[Path, list[Event]] = {}
        reads = set()
        for key, (start, b) in calls.items():
            end, out = results.get(key, (-1, {}))
            if host == "codex" and b.get("name") == "exec":
                b, out = _codex_exec(b, out)
            for root, action in _actions(b, scope, cwd).items():
                outcome = _outcome(out, action["op"]) if end > start and key not in ambiguous else {"state": "unknown"}
                if action["op"] == "shell" and outcome["state"] != "failed":
                    continue
                if action["op"] == "read":
                    if (root, action["path"]) in reads and outcome["state"] != "failed":
                        continue
                    reads.add((root, action["path"]))
                grouped.setdefault(root, []).append(dict(id=key, start=start, end=end, **action, **outcome))
        return {root: events for root, events in grouped.items() if len(events) <= 128}
    except (ValueError, AttributeError, TypeError, OSError, RuntimeError):
        return {}


def verification(events: list[Event]) -> str:
    """Require a completed change followed by an explicit same-scope retest."""
    changes = [e for e in events if e["op"] in ("edit", "write", "install")]
    tests = [e for e in events if e["op"] == "test"]
    if not changes:
        return "failed" if any(e["state"] == "failed" for e in events) else "unverified"
    last = changes[-1]
    after = [e for e in tests if e["start"] > last["start"]]
    if not after or last["state"] != "ok":
        return "failed" if last["state"] == "failed" else "unverified"
    if any(e["state"] != "ok" or e["end"] <= e["start"] for e in changes):
        return "unverified"
    end = max(e["end"] for e in changes)
    if any(e["start"] <= end < e["end"] or e["state"] == "unknown" for e in tests):
        return "unverified"
    if any(e["state"] == "failed" for e in after):
        return "failed"
    if not any(e["state"] == "failed" for e in tests):
        return "unverified"
    latest = {(e["dir"], e["target"]): e for e in after}
    for e in tests:
        if e["state"] == "failed":
            check = latest.get((e["dir"], e["target"]))
            if not check or e["end"] >= last["start"]:
                return "unverified"
    return "passed" if all(e.get("passed", 0) > 0 for e in latest.values()) else "unverified"


def submission(client: Any, observation: Event) -> Event:
    """Only attach evidence to a loopback daemon request."""
    if observation and getattr(client.base_url, "host", None) in ("127.0.0.1", "::1", "localhost"):
        return {"observation": observation}
    return {}


def validate_events(events: Any) -> list[Event]:
    """Validate the wire format again before durable storage or model use."""
    if not isinstance(events, list) or not 1 <= len(events) <= 128:
        raise ValueError
    seen = set()
    previous = -1
    for e in events:
        if not isinstance(e, dict) or e.get("op") not in ("read", "write", "edit", "test", "install", "shell"):
            raise ValueError
        if e.get("state") not in ("ok", "unknown", "failed") or e["id"] in seen:
            raise ValueError
        seen.add(e["id"])
        for k, v in e.items():
            if k in ("start", "end", "exit", "passed", "failed", "error_count"):
                if type(v) is not int or not -10000000 <= v <= 10000000:
                    raise ValueError
                continue
            if k in ("op", "state"):
                continue
            if k in ("path", "paths", "dir"):
                paths = v if k == "paths" else [v]
                if (
                    not isinstance(paths, list)
                    or len(paths) > 12
                    or any(len(p) > 180 or not _PATH.fullmatch(p) or ".." in p or _SECRET.search(p) for p in paths)
                ):
                    raise ValueError
                continue
            pattern = {
                "id": _ID,
                "error": _ERROR,
                "module": re.compile(r"[a-zA-Z_]\w{0,39}(?:\.\w{1,32})?"),
                "target": _TEST,
            }.get(k)
            if k == "target" and not _safe_target(v):
                raise ValueError
            if not pattern or len(v) > 240 or not pattern.fullmatch(v) or _SECRET.search(v):
                raise ValueError
        if e["start"] <= previous or (e["end"] <= e["start"] and e["state"] != "unknown"):
            raise ValueError
        if e["op"] == "test" and not (e.get("target") and e.get("dir")):
            raise ValueError
        previous = e["start"]
    return events

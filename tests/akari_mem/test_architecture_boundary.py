"""Enforce strict one-way dependency: hebb -> akari_mem, never akari_mem -> hebb."""

from __future__ import annotations

import ast
from pathlib import Path

AKARI_ROOT = Path(__file__).resolve().parents[2] / "src" / "akari_mem"
SIBLING_MODULES = frozenset(
    {
        "api_server",
        "chunker",
        "daemon_client",
        "embeddings",
        "env_loader",
        "migrate",
        "rerank",
        "server",
        "store",
        "tokenizer",
    }
)


def test_akari_mem_package_exists_and_imports_cleanly() -> None:
    import akari_mem
    import akari_mem.chunker
    import akari_mem.daemon_client
    import akari_mem.embeddings
    import akari_mem.env_loader
    import akari_mem.migrate
    import akari_mem.rerank
    import akari_mem.store
    import akari_mem.tokenizer

    assert akari_mem is not None


def test_akari_mem_never_imports_hebb_or_ahm() -> None:
    py_files = sorted(AKARI_ROOT.rglob("*.py"))
    assert len(py_files) >= 10, f"Expected >= 10 python files in {AKARI_ROOT}"
    violations: list[str] = []
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".", 1)[0]
                    if top in {"hebb", "ahm"}:
                        violations.append(f"{path}:{node.lineno} import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                top = mod.split(".", 1)[0]
                if top in {"hebb", "ahm"}:
                    violations.append(f"{path}:{node.lineno} from {mod}")
    assert not violations, "Forbidden reverse imports:\n" + "\n".join(violations)


def test_akari_mem_has_no_bare_sibling_imports() -> None:
    py_files = sorted(AKARI_ROOT.rglob("*.py"))
    assert len(py_files) >= 10, f"Expected >= 10 python files in {AKARI_ROOT}"
    violations: list[str] = []
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".", 1)[0]
                    if top in SIBLING_MODULES:
                        violations.append(f"{path}:{node.lineno} import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                if node.level == 0:
                    mod = node.module or ""
                    top = mod.split(".", 1)[0]
                    if top in SIBLING_MODULES:
                        violations.append(f"{path}:{node.lineno} from {mod}")
    assert not violations, "Bare sibling imports must use akari_mem.<module>:\n" + "\n".join(violations)

"""Enforce strict one-way dependency: hebb -> akari_mem, never akari_mem -> hebb."""

from __future__ import annotations

import ast
from pathlib import Path

AKARI_ROOT = Path(__file__).resolve().parents[2] / "src" / "akari_mem"


def test_akari_mem_package_exists_and_imports_cleanly() -> None:
    import akari_mem
    import akari_mem.chunker
    import akari_mem.daemon_client
    import akari_mem.env_loader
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
                    if alias.name == "hebb" or alias.name.startswith(("hebb.", "ahm.", "ahm")):
                        violations.append(f"{path}:{node.lineno} import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod == "hebb" or mod.startswith(("hebb.", "ahm.")) or mod == "ahm":
                    violations.append(f"{path}:{node.lineno} from {mod}")
    assert not violations, "Forbidden reverse imports:\n" + "\n".join(violations)

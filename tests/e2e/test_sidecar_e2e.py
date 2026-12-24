"""Isolated dual-process E2E tests for Hebb Mind + Akari-Mem sidecar v2.

Spawns real ``akari_mem`` sidecar and ``hebb`` server subprocesses in a
temporary ``AHM_HOME`` directory on ephemeral loopback ports, backed by a
lightweight deterministic local HTTP embedding stub so the suite runs fast and
offline without touching live ports (8321/37800/18080/18321/37801) or ``~/.hebb``.
"""

from __future__ import annotations

import hashlib
import http.server
import json
import math
import os
import shutil
import signal
import socket
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
import sqlite_vec

from akari_mem import backup as kb_backup_mod

pytestmark = pytest.mark.e2e

_EMBED_DIM = 64
_EMBED_MODEL = "e2e-deterministic-64d"
_STRIP_ENV_KEYS = (
    "HEBB_HOME",
    "HEBB_URL",
    "AKARI_MEM_HOME",
    "AKARI_MEM_DATA_DIR",
    "AKARI_MEM_PORT",
    "AKARI_MEM_URL",
    "AKARI_MEM_DB_PATH",
    "AKARI_MODEL_CACHE",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
)


def _find_ahm_bin() -> str:
    """Locate the ``ahm`` console script in the active virtualenv or PATH."""
    venv_bin = Path(sys.executable).parent / "ahm"
    if venv_bin.is_file() and os.access(venv_bin, os.X_OK):
        return str(venv_bin)
    found = shutil.which("ahm")
    if found:
        return found
    pytest.skip("`ahm` CLI entrypoint not found in active venv or PATH")


def _free_port() -> int:
    """Bind an ephemeral loopback port and release it for subprocess use."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _deterministic_vector(text: str, dim: int = _EMBED_DIM) -> list[float]:
    """Map *text* to a deterministic unit-L2 vector with character-ngram overlap."""
    vec = [0.0] * dim
    normalized = text.strip().lower()
    if not normalized:
        vec[0] = 1.0
        return vec

    grams: list[str] = []
    if len(normalized) < 2:
        grams.append(normalized)
    else:
        for i in range(len(normalized) - 1):
            grams.append(normalized[i : i + 2])
    for token in normalized.split():
        grams.append(f"tok:{token}")

    for gram in grams:
        digest = hashlib.blake2b(gram.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[idx] += sign

    norm = math.hypot(*vec)
    if norm == 0.0:
        vec[0] = 1.0
        return vec
    return [v / norm for v in vec]


class _FakeEmbeddingServer:
    """In-process OpenAI-compatible ``/v1/embeddings`` server for fast E2E runs."""

    def __init__(self, dim: int = _EMBED_DIM) -> None:
        self.dim = dim
        self.received_texts: list[str] = []
        self._lock = threading.Lock()
        parent = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                body = json.loads(raw.decode("utf-8"))
                raw_input = body.get("input", [])
                texts = [raw_input] if isinstance(raw_input, str) else list(raw_input)
                with parent._lock:
                    parent.received_texts.extend(str(t) for t in texts)
                data = [
                    {"index": idx, "embedding": _deterministic_vector(str(t), parent.dim)}
                    for idx, t in enumerate(texts)
                ]
                resp_bytes = json.dumps({"object": "list", "data": data}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp_bytes)))
                self.end_headers()
                self.wfile.write(resp_bytes)

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

        self._httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.port = int(self._httpd.server_address[1])
        self.url = f"http://127.0.0.1:{self.port}/v1/embeddings"
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    def snapshot_texts(self) -> list[str]:
        with self._lock:
            return list(self.received_texts)

    def close(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=5.0)


def _isolated_env(ahm_home: Path) -> dict[str, str]:
    """Build a clean subprocess environment isolated to *ahm_home*."""
    env = dict(os.environ)
    for key in _STRIP_ENV_KEYS:
        env.pop(key, None)
    env["AHM_HOME"] = str(ahm_home)
    env["NO_PROXY"] = "127.0.0.1,localhost"
    return env


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _port_open(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.3)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def _wait_for_condition(predicate: Any, *, timeout: float, interval: float = 0.15) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return bool(predicate())


def test_dual_process_sidecar_e2e_workflow(tmp_path: Path) -> None:
    """Verify full isolated dual-process lifecycle, shared /embed, federated search, backup, and clean stop."""
    ahm_bin = _find_ahm_bin()
    hebb_port = _free_port()
    kb_port = _free_port()
    while kb_port == hebb_port:
        kb_port = _free_port()

    embed_stub = _FakeEmbeddingServer(dim=_EMBED_DIM)
    ahm_home = tmp_path / "ahm-home"
    memory_dir = ahm_home / "memory"
    knowledge_dir = ahm_home / "knowledge"
    memory_dir.mkdir(parents=True, exist_ok=True)
    knowledge_dir.mkdir(parents=True, exist_ok=True)

    kb_db_path = knowledge_dir / "data" / "akari-mem.db"
    hebb_db_path = memory_dir / "hebb.db"

    kb_config = {
        "embedding": {
            "mode": "api",
            "url": embed_stub.url,
            "key": "e2e-local-stub",
            "model": _EMBED_MODEL,
            "dim": _EMBED_DIM,
        },
        "rerank": {"mode": "none"},
        "daemon": {
            "host": "127.0.0.1",
            "port": kb_port,
            "spawn_timeout_seconds": 30,
            "request_timeout_seconds": 30,
            "idle_shutdown_seconds": 600,
        },
        "log_level": "INFO",
    }
    (knowledge_dir / "config.json").write_text(json.dumps(kb_config, indent=2), encoding="utf-8")

    hebb_config = {
        "host": "127.0.0.1",
        "port": hebb_port,
        "embedding_enabled": True,
        "embedding_provider": "knowledge",
        "embedding_model": _EMBED_MODEL,
        "embedding_dim": _EMBED_DIM,
        "rerank_enabled": False,
        "akari_mem_url": f"http://127.0.0.1:{kb_port}",
        "akari_mem_db_path": str(kb_db_path),
        "engineering_mode": "denylist",
        "federated_timeout_seconds": 5.0,
    }
    (memory_dir / "hebb.json").write_text(json.dumps(hebb_config, indent=2), encoding="utf-8")

    env = _isolated_env(ahm_home)
    kb_base = f"http://127.0.0.1:{kb_port}"
    hebb_base = f"http://127.0.0.1:{hebb_port}"
    kb_pid = 0
    hebb_pid = 0

    try:
        # 1. Start isolated Akari-Mem sidecar + Hebb server
        kb_start = subprocess.run(
            [ahm_bin, "kb", "start"],
            env=env,
            capture_output=True,
            text=True,
            timeout=45,
            check=False,
        )
        assert kb_start.returncode == 0, f"ahm kb start failed:\n{kb_start.stdout}\n{kb_start.stderr}"

        svc_start = subprocess.run(
            [ahm_bin, "service", "start"],
            env=env,
            capture_output=True,
            text=True,
            timeout=45,
            check=False,
        )
        assert svc_start.returncode == 0, f"ahm service start failed:\n{svc_start.stdout}\n{svc_start.stderr}"

        with httpx.Client(trust_env=False, timeout=10.0) as client:
            kb_stats_initial = client.get(f"{kb_base}/stats")
            assert kb_stats_initial.status_code == 200
            kb_pid = int(kb_stats_initial.json().get("pid", 0))
            assert kb_pid > 0

            hebb_health = client.get(f"{hebb_base}/health")
            assert hebb_health.status_code == 200
            hebb_pid = int((memory_dir / "hebb.pid").read_text(encoding="utf-8").strip())
            assert hebb_pid > 0

            # 2. Save to sidecar with project="legal" -> pending flushes to 0
            save_kb_resp = client.post(
                f"{kb_base}/save",
                json={
                    "title": "劳动仲裁2N赔偿要点",
                    "text": "乐宜收劳动仲裁 2N 赔偿金按工龄双倍计算",
                    "tags": "legal,仲裁",
                    "project": "legal",
                    "source": "e2e",
                },
            )
            assert save_kb_resp.status_code == 200, save_kb_resp.text
            saved_kb = save_kb_resp.json()
            assert saved_kb["id"] > 0
            assert saved_kb["queued"] is True

            def _pending_flushed() -> bool:
                resp = client.get(f"{kb_base}/stats")
                if resp.status_code != 200:
                    return False
                data = resp.json()
                return data.get("index_queue_size") == 0 and data.get("warmup") == "ready"

            assert _wait_for_condition(_pending_flushed, timeout=20.0), "Sidecar pending queue did not flush to 0"

            with sqlite3.connect(str(kb_db_path)) as kb_conn:
                pending_rows = int(kb_conn.execute("SELECT COUNT(*) FROM pending").fetchone()[0])
                assert pending_rows == 0

            # 3. Save to Hebb -> verify embedding goes through sidecar POST /embed
            hebb_mem_text = "乐宜收劳动仲裁证据清单与 Rust fast-context-mcp-rs 冷启动低于 5ms"
            before_count = len(embed_stub.snapshot_texts())
            save_hebb_resp = client.post(
                f"{hebb_base}/api/v1/memories",
                json={
                    "content": hebb_mem_text,
                    "tags": ["rust", "arbitration"],
                },
            )
            assert save_hebb_resp.status_code in (200, 201), save_hebb_resp.text
            saved_hebb = save_hebb_resp.json()
            hebb_mem_id = saved_hebb["id"]

            new_embedded_texts = embed_stub.snapshot_texts()[before_count:]
            assert any(hebb_mem_text in t for t in new_embedded_texts), (
                f"Expected Hebb write to embed via sidecar /embed, saw: {new_embedded_texts}"
            )

            # Verify vector persisted in Hebb's sqlite-vec table with exact 64d width
            import hebb.storage._sqlite_compat  # noqa: F401  # ensure pysqlite3 compat on macOS

            hebb_conn = sys.modules["sqlite3"].connect(str(hebb_db_path))
            try:
                hebb_conn.enable_load_extension(True)
                sqlite_vec.load(hebb_conn)
                row = hebb_conn.execute(
                    "SELECT memory_id, length(embedding) FROM memory_embeddings WHERE memory_id = ?",
                    (hebb_mem_id,),
                ).fetchone()
                assert row is not None, "Expected vector row in Hebb memory_embeddings"
                assert int(row[1]) == _EMBED_DIM * 4
            finally:
                hebb_conn.close()

            # 4. POST /api/v1/search with include_knowledge=False vs True
            search_query = "乐宜收 劳动仲裁 2N 赔偿金"

            resp_hebb_only = client.post(
                f"{hebb_base}/api/v1/search",
                json={"query": search_query, "top_k": 5, "include_knowledge": False},
            )
            assert resp_hebb_only.status_code == 200, resp_hebb_only.text
            hebb_only_results = resp_hebb_only.json()["results"]
            assert len(hebb_only_results) >= 1
            assert all(r["memory"]["partition_id"] != "akari_mem" for r in hebb_only_results)

            resp_federated = client.post(
                f"{hebb_base}/api/v1/search",
                json={"query": search_query, "top_k": 6, "include_knowledge": True},
            )
            assert resp_federated.status_code == 200, resp_federated.text
            fed_results = resp_federated.json()["results"]
            hebb_hits = [r for r in fed_results if r["memory"]["partition_id"] != "akari_mem"]
            kb_hits = [r for r in fed_results if r["memory"]["partition_id"] == "akari_mem"]
            assert len(hebb_hits) >= 1, f"Expected Hebb hit in federated search: {fed_results}"
            assert len(kb_hits) >= 1, f"Expected akari_mem hit in federated search: {fed_results}"
            assert any("2N" in r["memory"]["content"] for r in kb_hits), f"Expected legal 2N memory in {kb_hits}"

        # 5. Run ahm kb backup -> SHA-256 verified hot backup
        backup_proc = subprocess.run(
            [ahm_bin, "kb", "backup"],
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert backup_proc.returncode == 0, f"ahm kb backup failed:\n{backup_proc.stdout}\n{backup_proc.stderr}"
        assert "Backup verified" in backup_proc.stdout
        assert "SHA-256:" in backup_proc.stdout

        backups_dir = knowledge_dir / "backups"
        manifests = list(backups_dir.glob("*.json"))
        assert len(manifests) == 1, f"Expected 1 backup manifest in {backups_dir}, found {manifests}"
        manifest_path = manifests[0]
        assert kb_backup_mod.verify_backup(manifest_path) is True
        manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
        snapshot_path = Path(manifest_data["snapshot_path"])
        assert snapshot_path.is_file()
        actual_sha256 = hashlib.sha256(snapshot_path.read_bytes()).hexdigest()
        assert actual_sha256 == manifest_data["sha256"]

        # 6. Clean shutdown of both processes with zero orphans
        stop_proc = subprocess.run(
            [ahm_bin, "service", "stop", "--with-kb"],
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert stop_proc.returncode == 0, f"ahm service stop --with-kb failed:\n{stop_proc.stdout}\n{stop_proc.stderr}"

        assert _wait_for_condition(lambda: not _port_open(hebb_port), timeout=10.0), "Hebb port still open after stop"
        assert _wait_for_condition(lambda: not _port_open(kb_port), timeout=10.0), "Sidecar port still open after stop"
        assert _wait_for_condition(lambda: not _pid_alive(hebb_pid), timeout=10.0), f"Hebb PID {hebb_pid} still alive"
        assert _wait_for_condition(lambda: not _pid_alive(kb_pid), timeout=10.0), f"Sidecar PID {kb_pid} still alive"
    finally:
        subprocess.run(
            [ahm_bin, "service", "stop", "--with-kb"],
            env=env,
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        for orphan_pid in (hebb_pid, kb_pid):
            if orphan_pid > 0 and _pid_alive(orphan_pid):
                try:
                    os.kill(orphan_pid, signal.SIGTERM)
                except OSError:
                    pass
        embed_stub.close()

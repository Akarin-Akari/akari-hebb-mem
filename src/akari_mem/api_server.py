"""
akari-mem HTTP daemon server.

ROLE (升级后职责):
=================
- 唯一加载 BGE-M3 + jina-reranker 模型的进程（GPU 共享）
- 同时为以下客户端提供 HTTP 服务:
    * MCP thin client (server.py) — Claude Code agents
    * Antigravity skill — 本地 GET/POST 调用
- Windows DETACHED_PROCESS 静默后台运行
- 单例机制: socket bind 抢占 (端口被占用即退出)

启动方式:
  python api_server.py                 # 前台启动 (调试)
  python api_server.py --daemon        # 后台 spawn 时的标志位
  python api_server.py --port 9900     # 自定义端口

Endpoints (向后兼容 + MCP 新增):
  GET    /health                                      → 健康检查（含 warmup 状态）
  GET    /list?limit=N                                → 最近 N 条
  GET    /search?q=&limit=&project=&tags=             → 快速 FTS5 搜索 (jieba 分词)
  GET    /deep?q=&limit=&project=&tags=&exclude_projects= → 深度向量+keyword+rerank 搜索
  GET    /memory?id=N                                 → 单条完整内容 (MCP 新增)
  POST   /embed body:{model,texts}                    → 共享 embedding 计算 (409 on model mismatch)
  POST   /save  body:{title,text,tags,project}        → 异步保存 (SQLite pending outbox + ChromaDB 后台刷盘)
  PUT    /update body:{id,title?,text?,tags?,project?} → 部分更新 (SQLite+FTS5 同步 + ChromaDB 异步)
  DELETE /delete?id=N                                 → 同步删除 (SQLite + pending tombstone → ChromaDB)
  GET    /stats                                       → 统计信息
  POST   /shutdown                                    → 优雅停机 (MCP 新增)
"""

from __future__ import annotations

import os
import sys

# ──────────────────────────────────────────────────────────────
# CRITICAL: Redirect OS-level stdout/stderr (fd 1/2) to log files
# ONLY in --daemon mode (NOT at bare import time so pytest and
# foreground debugging are not hijacked).
# Native libraries (ORT, cuDNN, TRT, transformers) write to fd 2
# directly; redirecting before heavy imports prevents pipe blocks.
# ──────────────────────────────────────────────────────────────
_stdio_redirected = False


def _redirect_daemon_stdio(data_dir: str) -> None:
    """Redirect OS-level fd 1/2 to daemon-stdout.log / daemon-stderr.log."""
    global _stdio_redirected
    if _stdio_redirected:
        return
    _stdio_redirected = True
    try:
        os.makedirs(data_dir, exist_ok=True)
        stderr_log = os.path.join(data_dir, "daemon-stderr.log")
        fd = os.open(stderr_log, os.O_WRONLY | os.O_CREAT | os.O_APPEND)
        os.dup2(fd, 2)
        os.close(fd)
        sys.stderr = os.fdopen(2, "w", buffering=1, encoding="utf-8", errors="replace")
    except Exception:
        pass

    # stdout 同样重定向 (DETACHED_PROCESS 下 stdout 也无效)
    try:
        stdout_log = os.path.join(data_dir, "daemon-stdout.log")
        fd_out = os.open(stdout_log, os.O_WRONLY | os.O_CREAT | os.O_APPEND)
        os.dup2(fd_out, 1)
        os.close(fd_out)
        sys.stdout = os.fdopen(1, "w", buffering=1, encoding="utf-8", errors="replace")
    except Exception:
        pass


_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
_SRC_ROOT = os.path.dirname(_PROJECT_ROOT)
if _SRC_ROOT not in sys.path:
    sys.path.insert(0, _SRC_ROOT)

from akari_mem.env_loader import resolve_config, setup  # noqa: E402

setup()

if "--daemon" in sys.argv:
    _redirect_daemon_stdio(resolve_config()["data_dir"])

# ──────────────────────────────────────────────────────────────
# CRITICAL: Preload CUDA + cuDNN DLLs from PyTorch's bundled runtime
# 完整从 server.py 搬过来 — 这是 GPU EP 工作的关键。
# 详细 rationale 见 server.py 顶部 / CLAUDE.md。
# ──────────────────────────────────────────────────────────────
if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
    try:
        import ctypes as _ctypes

        _venv_site = os.path.join(os.path.dirname(sys.executable), "..", "Lib", "site-packages")
        _torch_lib = os.path.normpath(os.path.join(_venv_site, "torch", "lib"))
        if os.path.isdir(_torch_lib):
            try:
                os.add_dll_directory(_torch_lib)
            except Exception:
                pass
            _PRELOAD_DLLS = (
                "cudart64_12.dll",
                "nvrtc64_120_0.dll",
                "nvrtc-builtins64_128.dll",
                "nvJitLink_120_0.dll",
                "cublas64_12.dll",
                "cublasLt64_12.dll",
                "cufft64_11.dll",
                "cufftw64_11.dll",
                "curand64_10.dll",
                "cusparse64_12.dll",
                "cusolver64_11.dll",
                "cusolverMg64_11.dll",
                "cudnn64_9.dll",
                "cudnn_graph64_9.dll",
                "cudnn_ops64_9.dll",
                "cudnn_heuristic64_9.dll",
                "cudnn_engines_precompiled64_9.dll",
                "cudnn_engines_runtime_compiled64_9.dll",
                "cudnn_cnn64_9.dll",
                "cudnn_adv64_9.dll",
            )
            for _dll in _PRELOAD_DLLS:
                _path = os.path.join(_torch_lib, _dll)
                if os.path.exists(_path):
                    try:
                        _ctypes.WinDLL(_path)
                    except OSError:
                        pass
    except Exception:
        pass

# ──────────────────────────────────────────────────────────────
# Silence model loading output BEFORE any imports
# ──────────────────────────────────────────────────────────────
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("SENTENCE_TRANSFORMERS_HOME", os.environ.get("AKARI_MODEL_CACHE", ""))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import ipaddress
import json
import logging
import signal
import socket
import sqlite3
import threading
import time
from contextlib import closing
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

# ──────────────────────────────────────────────────────────────
# CRITICAL: Remove polluting global Python 3.14 paths from sys.path
# 与 server.py 保持一致
# ──────────────────────────────────────────────────────────────
_BAD_PATH_MARKERS = [
    os.path.normcase(r"F:\python-libs"),
    os.path.normcase(r"C:\Python314"),
]
sys.path[:] = [
    _p
    for _p in sys.path
    if not any(os.path.normcase(os.path.abspath(_p)).startswith(_bad) for _bad in _BAD_PATH_MARKERS)
]
os.environ.pop("PYTHONPATH", None)
os.environ.pop("AKARI_MEM_LIBS", None)

# Pre-import heavy libs that write to stderr at import time
try:
    import chromadb  # noqa: F401 — grpc/protobuf init writes to stderr
except ImportError:
    pass

from akari_mem.store import MemoryStore  # noqa: E402
from akari_mem.tokenizer import tokenize_for_fts, tokenize_query  # noqa: E402


def load_config() -> dict[str, Any]:
    return resolve_config()


config = load_config()
DATA_DIR = config["data_dir"]
DB_PATH = os.path.join(DATA_DIR, "akari-mem.db")
PIDFILE = os.path.join(DATA_DIR, "daemon.pid")

# Daemon config (host/port/idle_shutdown) — default port 37801 (overridable via config.json or --port)
_daemon_cfg = config.get("daemon", {}) if isinstance(config, dict) else {}
DAEMON_HOST = _daemon_cfg.get("host", "127.0.0.1")
DAEMON_PORT = int(_daemon_cfg.get("port", 37801))
DAEMON_IDLE_SHUTDOWN = float(_daemon_cfg.get("idle_shutdown_seconds", 1800.0))


# Pre-import torch only when needed (local embedding/rerank mode)
def _peek_mode(section: str) -> str:
    try:
        return str(config.get(section, {}).get("mode", "")).lower()
    except Exception:
        return ""


_emb_mode = _peek_mode("embedding")
_rnk_mode = _peek_mode("rerank")
_needs_torch = _emb_mode in ("local", "auto") or _rnk_mode in ("local", "auto")

if _needs_torch:
    try:
        from akari_mem.embeddings import ensure_hf_hub_compat

        ensure_hf_hub_compat()
        import sentence_transformers  # noqa: F401
    except ImportError:
        pass
    try:
        import torch  # noqa: F401
    except ImportError:
        pass

logging.basicConfig(
    level=getattr(logging, config.get("log_level", "INFO")),
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stderr)],
)
logger = logging.getLogger("akari-daemon")


# ──────────────────────────────────────────────────────────────
# Store + Background Workers (从 server.py 搬过来)
# ──────────────────────────────────────────────────────────────
_store: MemoryStore | None = None
_store_lock = threading.Lock()
_warmup_state = "idle"  # idle → loading → ready | failed
_warmup_error: str = ""
_index_queue = threading.Event()
_index_stop = threading.Event()
_last_request_at = 0.0  # 用于 daemon 自我关闭
_request_lock = threading.Lock()

# Concurrency control for deep search / embedding / idle-unload
_deep_search_lock = threading.Lock()


def _touch_request() -> None:
    """每个 HTTP 请求都会 touch，用于 idle-shutdown / idle-unload。"""
    global _last_request_at
    with _request_lock:
        _last_request_at = time.monotonic()


# ──────────────────────────────────────────────────────────────
# Idle-Unload Watchdog (从 server.py 搬过来)
# ──────────────────────────────────────────────────────────────
class IdleUnloadManager:
    def __init__(self, idle_timeout_seconds: float = 600.0, check_interval: float = 60.0):
        self.idle_timeout = idle_timeout_seconds
        self.check_interval = check_interval
        self._last_activity = 0.0
        self._in_flight = 0
        self._lock = threading.Lock()
        self._targets: list[tuple[str, Any]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.enabled = True

    def register(self, name: str, get_provider_fn: Any) -> None:
        self._targets.append((name, get_provider_fn))

    def touch(self) -> None:
        with self._lock:
            self._last_activity = time.monotonic()

    def begin_request(self) -> None:
        with self._lock:
            self._in_flight += 1
            self._last_activity = time.monotonic()

    def end_request(self) -> None:
        with self._lock:
            self._in_flight = max(0, self._in_flight - 1)
            self._last_activity = time.monotonic()

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._loop, daemon=True, name="idle-unload-watchdog")
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _check_once(self) -> None:
        if not self.enabled:
            return
        with self._lock:
            if self._in_flight > 0:
                return
            last = self._last_activity
        if last == 0.0:
            return
        idle_for = time.monotonic() - last
        if idle_for < self.idle_timeout:
            return
        for name, get_provider in self._targets:
            try:
                p = get_provider()
                if p is None:
                    continue
                if hasattr(p, "is_loaded") and p.is_loaded():
                    # Serialize unload with active inference and re-check both
                    # in-flight count and _last_activity after acquiring _deep_search_lock.
                    with _deep_search_lock:
                        with self._lock:
                            if self._in_flight > 0 or self._last_activity != last:
                                continue
                        if hasattr(p, "is_loaded") and p.is_loaded():
                            logger.info(f"[idle-unload] {name} idle for {idle_for:.0f}s, unloading")
                            p.unload()
            except Exception as e:
                logger.warning(f"[idle-unload] failed to unload {name}: {e}")
        with self._lock:
            if self._in_flight == 0 and self._last_activity == last:
                self._last_activity = 0.0

    def _loop(self) -> None:
        while not self._stop.wait(self.check_interval):
            self._check_once()


_iu_cfg = config.get("idle_unload", {}) if isinstance(config, dict) else {}
_iu_enabled = bool(_iu_cfg.get("enabled", True))
_iu_timeout = float(_iu_cfg.get("timeout_seconds", 600.0))
_iu_targets = list(_iu_cfg.get("targets", ["reranker", "embedding"]))

_unload_mgr = IdleUnloadManager(
    idle_timeout_seconds=_iu_timeout,
    check_interval=min(60.0, _iu_timeout / 10.0),
)
_unload_mgr.enabled = _iu_enabled


def _register_unload_targets() -> None:
    if "embedding" in _iu_targets:
        _unload_mgr.register(
            "embedding",
            lambda: _store._provider if _store is not None else None,
        )
    if "reranker" in _iu_targets:
        _unload_mgr.register(
            "reranker",
            lambda: _store._reranker if _store is not None else None,
        )


# ──────────────────────────────────────────────────────────────
# Store accessor + warmup (从 server.py 搬过来, 精简)
# ──────────────────────────────────────────────────────────────
def _warmup_log(msg: str) -> None:
    try:
        with open(os.path.join(DATA_DIR, "warmup.log"), "a", encoding="utf-8") as f:
            f.write(f"[{time.strftime('%H:%M:%S')}] {msg}\n")
            f.flush()
    except Exception:
        pass


def get_store(timeout: float = 60.0) -> MemoryStore:
    """获取 MemoryStore 全局单例，与 warmup 线程协作。"""
    global _store
    if _store is not None:
        return _store

    # warmup 在跑就等
    if _warmup_state == "loading":
        deadline = time.time() + timeout
        while _store is None and _warmup_state == "loading":
            if time.time() > deadline:
                logger.warning(f"get_store: warmup did not finish within {timeout}s")
                break
            time.sleep(0.05)
        if _store is not None:
            return _store

    # fallback: 同步构建
    created = False
    with _store_lock:
        if _store is None:
            from akari_mem.embeddings import create_provider
            from akari_mem.rerank import create_reranker

            p = create_provider(config.get("embedding", {}))
            r = create_reranker(config.get("rerank", {}))
            _store = MemoryStore(data_dir=DATA_DIR, embedding_provider=p, reranker=r)
            created = True
    # 若 _init_chroma 检测到 embedding 模型变更并重填了 pending，唤醒后台索引线程
    if created and _pending_count(_store.db_path) > 0:
        _index_queue.set()
    return _store


def _background_warmup() -> None:
    global _warmup_state, _warmup_error, _store
    _warmup_state = "loading"
    time.sleep(0.5)  # let HTTP server start
    try:
        if _store is not None:
            _warmup_state = "ready"
            if _pending_count(_store.db_path) > 0:
                _index_queue.set()
            return
        _warmup_log("Warmup started")
        from akari_mem.embeddings import create_provider
        from akari_mem.rerank import create_reranker

        _warmup_log("Step 1: create_provider...")
        p = create_provider(config.get("embedding", {}))
        _warmup_log(f"Step 1 done: {type(p).__name__}")
        # Step 1.5 — eager-load & prime local/ONNX embedding provider so the
        # first POST /embed from Hebb does not pay cold-load + MPS kernel compilation.
        try:
            _emb_load_fn = getattr(p, "_load", None)
            if callable(_emb_load_fn):
                _warmup_log(f"Step 1.5: eager-load & prime {type(p).__name__}...")
                _emb_load_fn()
                p.embed(["warmup"])
                _warmup_log(f"Step 1.5 done: {type(p).__name__} loaded and primed")
            else:
                _warmup_log(f"Step 1.5 SKIP: {type(p).__name__} has no _load() — skipping eager prime")
        except Exception as _emb_eager_err:
            _warmup_log(f"Step 1.5 FAILED (continuing with lazy init fallback): {_emb_eager_err}")
        _warmup_log("Step 2: create_reranker...")
        r = create_reranker(config.get("rerank", {}))
        _warmup_log(f"Step 2 done: {type(r).__name__}")
        # Step 2.5 — eager-load & prime local/ONNX reranker session so the first
        # /deep or /rerank call does NOT pay lazy-init + MPS shader compile penalty.
        try:
            _eager_load_fn = getattr(r, "_load", None)
            if callable(_eager_load_fn):
                _warmup_log(f"Step 2.5: eager-load & prime {type(r).__name__}...")
                _eager_load_fn()
                if hasattr(r, "score_texts"):
                    r.score_texts("warmup", ["warmup"])
                _warmup_log(f"Step 2.5 done: {type(r).__name__} loaded and primed")
            else:
                _warmup_log(f"Step 2.5 SKIP: {type(r).__name__} has no _load() — nothing to eager-load")
        except Exception as _eager_err:
            _warmup_log(f"Step 2.5 FAILED (continuing with lazy init fallback): {_eager_err}")
        _warmup_log("Step 3: MemoryStore init...")
        _store_obj = MemoryStore(data_dir=DATA_DIR, embedding_provider=p, reranker=r)
        _warmup_log("Step 3 done")
        with _store_lock:
            if _store is None:
                _store = _store_obj
            active_store = _store
        try:
            tokenize_for_fts("分词")
        except Exception as exc:
            _warmup_log(f"Tokenizer warmup failed, retry on first use: {exc}")
        _warmup_state = "ready"
        try:
            _unload_mgr.touch()
        except Exception:
            pass
        # 若存在历史 pending 或 _init_chroma 因模型切换重填了 pending，唤醒后台索引线程
        if _pending_count(active_store.db_path) > 0:
            _index_queue.set()
        _warmup_log("Warmup COMPLETE")
    except Exception as e:
        _warmup_state = "failed"
        _warmup_error = str(e)
        import traceback

        _warmup_log(f"Warmup FAILED: {e}\n{traceback.format_exc()}")


# ──────────────────────────────────────────────────────────────
# Save fast-path: SQLite immediate + durable pending outbox worker
# ──────────────────────────────────────────────────────────────
def _save_to_sqlite(title: str, text: str, tags: str, project: str, source: str) -> int:
    now = datetime.now(timezone.utc).isoformat()
    with closing(_db()) as db, db:
        cur = db.execute(
            "INSERT INTO memories (title, text, tags, project, source, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (title, text, tags, project, source, now, now),
        )
        assert cur.lastrowid is not None
        mem_id = int(cur.lastrowid)
        tok_title = tokenize_for_fts(title)
        tok_text = tokenize_for_fts(text)
        db.execute(
            "INSERT INTO memories_fts(rowid, title, text, tags) VALUES (?, ?, ?, ?)",
            (mem_id, tok_title, tok_text, tags),
        )
    return mem_id


def _index_worker() -> None:
    """后台线程: 被 _index_queue (threading.Event) 唤醒后将 SQLite pending outbox 刷到 ChromaDB。"""
    while not _index_stop.is_set():
        _index_queue.wait()
        if _index_stop.is_set():
            break
        _index_queue.clear()
        try:
            with _deep_search_lock:
                try:
                    get_store().flush_index()
                finally:
                    try:
                        _unload_mgr.touch()
                    except Exception:
                        pass
        except Exception:
            logger.exception("Index pending, retrying in 10s")
            if _index_stop.wait(10.0):
                break
            _index_queue.set()


def _pending_count(db_path: str | None = None) -> int:
    path = db_path or DB_PATH
    if not os.path.exists(path):
        return 0
    with closing(_db(path)) as db:
        try:
            return int(db.execute("SELECT COUNT(*) FROM pending").fetchone()[0])
        except sqlite3.OperationalError:
            return 0


# ──────────────────────────────────────────────────────────────
# Direct SQLite helpers (instant, no models)
# ──────────────────────────────────────────────────────────────
def _db(db_path: str | None = None) -> sqlite3.Connection:
    db = sqlite3.connect(db_path or DB_PATH)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA busy_timeout=5000")
    return db


def _list_recent(limit: int = 10) -> list[dict[str, Any]]:
    if not os.path.exists(DB_PATH):
        return []
    with closing(_db()) as db:
        rows = db.execute("SELECT * FROM memories ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    return [dict(r) for r in rows]


def _quick_search(
    query: str,
    limit: int = 5,
    project: str | None = None,
    tags: str | None = None,
    projects: list[str] | tuple[str, ...] | None = None,
    exclude_projects: list[str] | tuple[str, ...] | None = None,
) -> list[dict[str, Any]]:
    """FTS5 keyword search with jieba tokenization and optional filters."""
    if not os.path.exists(DB_PATH):
        return []
    if projects is not None and len(projects) == 0:
        return []
    tokenized = tokenize_query(query)

    extra_where = ""
    extra_params: list[Any] = []
    if projects is not None:
        extra_where += " AND m.project IN (" + ",".join("?" * len(projects)) + ")"
        extra_params.extend(projects)
    if project:
        extra_where += " AND m.project = ?"
        extra_params.append(project)
    if exclude_projects:
        extra_where += " AND m.project NOT IN (" + ",".join("?" * len(exclude_projects)) + ")"
        extra_params.extend(exclude_projects)
    if tags:
        extra_where += " AND instr(lower(m.tags), lower(?)) > 0"
        extra_params.append(tags)

    base_sql = (
        "SELECT m.* FROM memories m "
        "JOIN memories_fts f ON m.id = f.rowid "
        "WHERE memories_fts MATCH ?" + extra_where + " "
        "ORDER BY rank LIMIT ?"
    )
    with closing(_db()) as db:
        try:
            rows = db.execute(base_sql, (tokenized, *extra_params, limit)).fetchall()
        except Exception:
            # FTS5 syntax fallback → OR terms
            terms = [t.strip() for t in tokenized.split() if t.strip()]
            fts_q = " OR ".join(f'"{t}"' for t in terms)
            try:
                rows = db.execute(base_sql, (fts_q, *extra_params, limit)).fetchall()
            except Exception:
                rows = []
    return [dict(r) for r in rows]


def _get_memory(memory_id: int) -> dict[str, Any] | None:
    if not os.path.exists(DB_PATH):
        return None
    with closing(_db()) as db:
        row = db.execute("SELECT * FROM memories WHERE id = ?", (memory_id,)).fetchone()
    return dict(row) if row else None


def _delete_full(memory_id: int) -> bool:
    """同步删除 SQLite + FTS5，并通过 pending tombstone 异步清理 ChromaDB。"""
    db = _db()
    try:
        db.execute("BEGIN IMMEDIATE")
        # Read original data for FTS5 content-sync delete
        row = db.execute("SELECT title, text, tags FROM memories WHERE id = ?", (memory_id,)).fetchone()
        if not row:
            db.rollback()
            return False
        # Delete from FTS5 first (requires original values for content-sync)
        tok_title = tokenize_for_fts(row["title"])
        tok_text = tokenize_for_fts(row["text"])
        db.execute(
            "INSERT INTO memories_fts(memories_fts, rowid, title, text, tags) VALUES ('delete', ?, ?, ?, ?)",
            (memory_id, tok_title, tok_text, row["tags"]),
        )
        # Delete from SQLite (AFTER DELETE trigger enqueues tombstone in pending)
        cur = db.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
        db.commit()
        deleted = cur.rowcount > 0
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()

    if deleted:
        _index_queue.set()
    return deleted


def _update_in_sqlite(memory_id: int, updates: dict[str, Any]) -> tuple[dict[str, Any] | None, set[str] | None]:
    """
    部分更新 SQLite + FTS5。

    Args:
        memory_id: 要更新的记录 ID
        updates: dict，可选 key: title, text, tags, project
                 只更新 dict 中存在的 key

    Returns:
        (updated_record_dict, changed_fields_set) 或 (None, None) if not found
    """
    db = _db()
    try:
        db.execute("BEGIN IMMEDIATE")
        row = db.execute("SELECT * FROM memories WHERE id = ?", (memory_id,)).fetchone()
        if not row:
            db.rollback()
            return None, None

        old = dict(row)
        changed: set[str] = set()

        # Determine which fields actually change
        updatable = ("title", "text", "tags", "project")
        set_clauses: list[str] = []
        params: list[Any] = []
        for field in updatable:
            if field in updates:
                new_val = updates[field]
                if new_val != old[field]:
                    changed.add(field)
                    set_clauses.append(f"{field} = ?")
                    params.append(new_val)

        # Avoid executing a no-op UPDATE that would fire pending_UPDATE and poison
        # the outbox without waking _index_worker.
        if not changed:
            db.rollback()
            return old, set()  # nothing actually changed

        # Always bump updated_at
        now = datetime.now(timezone.utc).isoformat()
        set_clauses.append("updated_at = ?")
        params.append(now)
        params.append(memory_id)

        db.execute(
            f"UPDATE memories SET {', '.join(set_clauses)} WHERE id = ?",
            params,
        )

        # FTS5 content-sync: delete old → insert new
        tok_old_title = tokenize_for_fts(old["title"])
        tok_old_text = tokenize_for_fts(old["text"])
        db.execute(
            "INSERT INTO memories_fts(memories_fts, rowid, title, text, tags) VALUES ('delete', ?, ?, ?, ?)",
            (memory_id, tok_old_title, tok_old_text, old["tags"]),
        )

        # Build new values (merged)
        new_title = updates.get("title", old["title"])
        new_text = updates.get("text", old["text"])
        new_tags = updates.get("tags", old["tags"])
        tok_new_title = tokenize_for_fts(new_title)
        tok_new_text = tokenize_for_fts(new_text)
        db.execute(
            "INSERT INTO memories_fts(rowid, title, text, tags) VALUES (?, ?, ?, ?)",
            (memory_id, tok_new_title, tok_new_text, new_tags),
        )

        db.commit()

        # Re-read full record after update
        updated_row = db.execute("SELECT * FROM memories WHERE id = ?", (memory_id,)).fetchone()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()

    return (dict(updated_row) if updated_row else old), changed


def _get_stats() -> dict[str, Any]:
    if not os.path.exists(DB_PATH):
        return {
            "total": 0,
            "warmup": _warmup_state,
            "models_loaded": False,
            "embedding_loaded": False,
            "reranker_loaded": False,
        }
    with closing(_db()) as db:
        total = db.execute("SELECT COUNT(*) as cnt FROM memories").fetchone()["cnt"]
        latest = db.execute("SELECT title FROM memories ORDER BY id DESC LIMIT 1").fetchone()
        projects: dict[str, int] = {}
        for row in db.execute("SELECT project, COUNT(*) as cnt FROM memories WHERE project != '' GROUP BY project"):
            projects[row["project"]] = row["cnt"]

    # Per-model load state — checks whether the ONNX InferenceSession is
    # actually materialized in memory, not just whether the Python wrapper
    # object exists.
    embedding_loaded = False
    reranker_loaded = False
    if _store is not None:
        try:
            _p = getattr(_store, "_provider", None)
            embedding_loaded = bool(_p is not None and hasattr(_p, "is_loaded") and _p.is_loaded())
        except Exception:
            pass
        try:
            _r = getattr(_store, "_reranker", None)
            reranker_loaded = bool(_r is not None and hasattr(_r, "is_loaded") and _r.is_loaded())
        except Exception:
            pass

    emb_name = config.get("embedding", {}).get("model", "default")
    rnk_name = config.get("rerank", {}).get("model", "none")
    if _store is not None:
        try:
            if getattr(_store, "_provider", None) is not None:
                emb_name = f"{_store._provider.model_name} [{type(_store._provider).__name__}]"
            if getattr(_store, "_reranker", None) is not None:
                rnk_name = f"{_store._reranker.model_name} [{type(_store._reranker).__name__}]"
        except Exception:
            pass

    return {
        "total": total,
        "latest": latest["title"] if latest else None,
        "embedding": emb_name,
        "rerank": rnk_name,
        "models_loaded": _store is not None,
        "embedding_loaded": embedding_loaded,
        "reranker_loaded": reranker_loaded,
        "warmup": _warmup_state,
        "warmup_error": _warmup_error or None,
        "index_queue_size": _pending_count(),
        "projects": projects,
        "pid": os.getpid(),
        "uptime_seconds": int(time.monotonic() - _START_TIME),
    }


# ──────────────────────────────────────────────────────────────
# DNS Rebinding protection & query parameter parsing helpers
# ──────────────────────────────────────────────────────────────
def _is_loopback_hostname(hostname: str | None) -> bool:
    if not hostname:
        return False
    host = hostname.lower()
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _is_valid_loopback_host_header(host_header: str | None) -> bool:
    """Validate Host header refers to a loopback host on any valid port."""
    if not host_header:
        return False
    raw = host_header.strip()
    if not raw or any(ch in raw for ch in (" ", "\t", "/", "\\", "@", "?", "#")):
        return False
    try:
        parsed = urlparse(f"http://{raw}")
        port = parsed.port
    except ValueError:
        return False
    if parsed.username is not None or parsed.password is not None:
        return False
    if parsed.path or parsed.query or parsed.fragment:
        return False
    if port is not None and port == 0:
        return False
    return _is_loopback_hostname(parsed.hostname)


def _is_valid_loopback_origin_header(origin_header: str) -> bool:
    """Validate Origin header refers to an http(s) loopback origin on any valid port."""
    raw = origin_header.strip()
    if not raw or any(ch in raw for ch in (" ", "\t", "\\", "@", "?", "#")):
        return False
    try:
        parsed = urlparse(raw)
        port = parsed.port
    except ValueError:
        return False
    if parsed.scheme not in ("http", "https"):
        return False
    if parsed.username is not None or parsed.password is not None:
        return False
    if parsed.path not in ("", "/") or parsed.query or parsed.fragment:
        return False
    if port is not None and port == 0:
        return False
    return _is_loopback_hostname(parsed.hostname)


def _parse_str_list_param(qs: dict[str, list[str]], name: str) -> list[str] | None:
    """Parse list query param accepting JSON arrays, comma-separated values, or repeated params."""
    if name not in qs:
        return None
    raw_values = qs[name]
    result: list[str] = []
    for raw in raw_values:
        val = raw.strip()
        if not val:
            continue
        if val.startswith("["):
            parsed = json.loads(val)
            if not isinstance(parsed, list) or not all(isinstance(v, str) for v in parsed):
                raise ValueError(f"invalid {name}")
            result.extend(v for v in parsed if v)
        else:
            result.extend(part.strip() for part in val.split(",") if part.strip())
    return result


# ──────────────────────────────────────────────────────────────
# HTTP Handler
# ──────────────────────────────────────────────────────────────
class AkariMemHandler(BaseHTTPRequestHandler):
    def _json(self, data: Any, status: int = 200, *, search_mode: str | None = None) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        try:
            self.send_response(status)
            if search_mode:
                self.send_header("X-AHM-Search-Mode", search_mode)
                if search_mode == "fts-fallback":
                    self.send_header("X-AHM-Degraded", "vector-unavailable")
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            logger.debug("Client disconnected before response completed (%s)", self.path)

    def parse_request(self) -> bool:
        if not super().parse_request():
            return False
        host_headers = self.headers.get_all("Host") or []
        origin_headers = self.headers.get_all("Origin") or []
        if len(host_headers) != 1 or not _is_valid_loopback_host_header(host_headers[0]):
            self.send_error(403, "Forbidden Host header")
            return False
        if len(origin_headers) > 1 or (
            len(origin_headers) == 1 and not _is_valid_loopback_origin_header(origin_headers[0])
        ):
            self.send_error(403, "Forbidden Origin header")
            return False
        return True

    def _body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", 0))
        if length < 0:
            raise ValueError("Invalid Content-Length")
        value = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
        if not isinstance(value, dict):
            raise ValueError("Expected JSON object")
        return value

    def do_GET(self) -> None:
        _touch_request()
        parsed = urlparse(self.path)
        qs = parse_qs(parsed.query)
        path = parsed.path.rstrip("/") or "/"

        limit = 10 if path == "/list" else 5
        if path in ("/list", "/search", "/deep"):
            try:
                limit = int(qs.get("limit", [limit])[0])
                if not 1 <= limit <= 2**63 - 1:
                    raise ValueError
            except ValueError:
                self._json({"error": "invalid limit"}, 400)
                return

        try:
            if path == "/health":
                stats = _get_stats()
                self._json(
                    {
                        "status": "ok",
                        "total": stats["total"],
                        "warmup": stats["warmup"],
                        "models_loaded": stats["models_loaded"],
                        "embedding_loaded": stats["embedding_loaded"],
                        "reranker_loaded": stats["reranker_loaded"],
                    }
                )

            elif path == "/list":
                self._json(_list_recent(limit))

            elif path == "/search":
                q = qs.get("q", [""])[0]
                project = qs.get("project", [""])[0] or None
                tags = qs.get("tags", [""])[0] or None
                if not q:
                    self._json({"error": "missing ?q= parameter"}, 400)
                    return
                try:
                    projects = _parse_str_list_param(qs, "projects")
                    exclude_projects = _parse_str_list_param(qs, "exclude_projects")
                except (ValueError, json.JSONDecodeError):
                    self._json({"error": "invalid project filter"}, 400)
                    return
                self._json(
                    _quick_search(
                        q,
                        limit,
                        project=project,
                        tags=tags,
                        projects=projects,
                        exclude_projects=exclude_projects,
                    )
                )

            elif path == "/deep":
                q = qs.get("q", [""])[0]
                project = qs.get("project", [""])[0] or None
                tags = qs.get("tags", [""])[0] or None
                if not q:
                    self._json({"error": "missing ?q= parameter"}, 400)
                    return
                try:
                    projects = _parse_str_list_param(qs, "projects")
                    exclude_projects = _parse_str_list_param(qs, "exclude_projects")
                except (ValueError, json.JSONDecodeError):
                    self._json({"error": "invalid project filter"}, 400)
                    return
                # 仅在模型推理阶段持有 _deep_search_lock（embed / rerank），
                # 同时通过 _unload_mgr.begin_request/end_request 防止整个检索期间被空闲卸载。
                try:
                    try:
                        _unload_mgr.begin_request()
                    except Exception:
                        pass
                    try:
                        results = get_store().deep_search(
                            q,
                            limit,
                            project=project,
                            tags=tags,
                            projects=projects,
                            exclude_projects=exclude_projects,
                            inference_lock=_deep_search_lock,
                        )
                        mode = "hybrid"
                    except Exception:
                        logger.exception("Vector search unavailable, falling back to FTS")
                        results = _quick_search(
                            q,
                            limit,
                            project=project,
                            tags=tags,
                            projects=projects,
                            exclude_projects=exclude_projects,
                        )
                        mode = "fts-fallback"
                finally:
                    try:
                        _unload_mgr.end_request()
                    except Exception:
                        pass
                self._json(results, search_mode=mode)

            elif path == "/memory":
                try:
                    mid = int(qs.get("id", ["0"])[0])
                except ValueError:
                    self._json({"error": "invalid id"}, 400)
                    return
                if not 1 <= mid <= 2**63 - 1:
                    self._json({"error": "missing ?id= parameter"}, 400)
                    return
                rec = _get_memory(mid)
                if rec is None:
                    self._json({"error": "not found", "id": mid}, 404)
                else:
                    self._json(rec)

            elif path == "/stats":
                self._json(_get_stats())

            else:
                self._json(
                    {
                        "error": "not found",
                        "endpoints": [
                            "/health",
                            "/list",
                            "/search",
                            "/deep",
                            "/embed",
                            "/rerank",
                            "/memory",
                            "/stats",
                        ],
                    },
                    404,
                )
        except Exception as e:
            logger.exception(f"GET {path}: {e}")
            self._json({"error": str(e)}, 500)

    def do_POST(self) -> None:
        _touch_request()
        path = urlparse(self.path).path.rstrip("/") or "/"
        try:
            if path == "/embed":
                try:
                    body = self._body()
                except (ValueError, OverflowError):
                    self._json({"error": "invalid JSON object"}, 400)
                    return
                if (
                    not isinstance(body.get("model"), str)
                    or not isinstance(body.get("texts"), list)
                    or not all(isinstance(t, str) for t in body["texts"])
                ):
                    self._json({"error": "invalid embedding request"}, 400)
                    return
                mismatch_error: dict[str, Any] | None = None
                vectors: list[list[float]] = []
                with _deep_search_lock:
                    try:
                        try:
                            _unload_mgr.begin_request()
                        except Exception:
                            pass
                        store = get_store()
                        if body["model"] != store._provider.model_name:
                            mismatch_error = {
                                "error": "incompatible model",
                                "requested": body["model"],
                                "active": store._provider.model_name,
                            }
                        elif body["texts"]:
                            vectors = store._provider.embed(body["texts"])
                    finally:
                        try:
                            _unload_mgr.end_request()
                        except Exception:
                            pass
                if mismatch_error is not None:
                    self._json(mismatch_error, 409)
                    return
                self._json(vectors)

            elif path == "/rerank":
                try:
                    body = self._body()
                except (ValueError, OverflowError):
                    self._json({"error": "invalid JSON object"}, 400)
                    return
                query = body.get("query")
                documents = body.get("documents")
                if (
                    not isinstance(query, str)
                    or not isinstance(documents, list)
                    or not all(isinstance(doc, str) for doc in documents)
                ):
                    self._json({"error": "invalid rerank request"}, 400)
                    return
                rerank_scores: list[float] = []
                rerank_model = ""
                unavailable = False
                with _deep_search_lock:
                    try:
                        try:
                            _unload_mgr.begin_request()
                        except Exception:
                            pass
                        store = get_store()
                        reranker = getattr(store, "_reranker", None)
                        if (
                            reranker is None
                            or type(reranker).__name__ == "NoReranker"
                            or getattr(reranker, "model_name", "none") == "none"
                        ):
                            unavailable = True
                        else:
                            rerank_model = str(reranker.model_name)
                            if documents:
                                if hasattr(reranker, "score_texts"):
                                    rerank_scores = [float(s) for s in reranker.score_texts(query, documents)]
                                else:
                                    docs = [{"_idx": i, "title": "", "text": doc} for i, doc in enumerate(documents)]
                                    ranked = reranker.rerank(query, docs, top_k=len(docs))
                                    rerank_scores = [0.0] * len(documents)
                                    for item in ranked:
                                        rerank_scores[int(item["_idx"])] = float(item.get("rerank_score", 0.0))
                    finally:
                        try:
                            _unload_mgr.end_request()
                        except Exception:
                            pass
                if unavailable:
                    self._json({"error": "reranker unavailable"}, 503)
                    return
                self._json({"scores": rerank_scores, "model": rerank_model})

            elif path == "/save":
                try:
                    body = self._body()
                except (ValueError, OverflowError):
                    self._json({"error": "invalid JSON object"}, 400)
                    return
                title = body.get("title", "")
                text = body.get("text", "")
                tags = body.get("tags", "")
                project = body.get("project", "")
                source = body.get("source", "api")
                if not all(isinstance(v, str) for v in (title, text, tags, project, source)) or not title or not text:
                    self._json({"error": "title and text required"}, 400)
                    return
                # Fast path: SQLite + FTS5 同步落盘 (trigger 写入 pending)
                mem_id = _save_to_sqlite(title, text, tags, project, source)
                # 唤醒后台 ChromaDB 刷盘线程
                try:
                    _unload_mgr.touch()
                except Exception:
                    pass
                _index_queue.set()
                self._json(
                    {
                        "id": mem_id,
                        "title": title,
                        "queued": True,
                        "pending_index": _pending_count(),
                        "warmup": _warmup_state,
                    }
                )

            elif path == "/shutdown":
                logger.info("Shutdown requested via HTTP")
                self._json({"status": "shutting down", "pid": os.getpid()})
                # 延迟关闭 (让响应发出去)
                threading.Thread(target=_graceful_shutdown, daemon=True, name="shutdown").start()

            else:
                self._json({"error": "not found"}, 404)
        except Exception as e:
            logger.exception(f"POST {path}: {e}")
            self._json({"error": str(e)}, 500)

    def do_PUT(self) -> None:
        _touch_request()
        path = urlparse(self.path).path.rstrip("/") or "/"
        try:
            if path == "/update":
                try:
                    body = self._body()
                except (ValueError, OverflowError):
                    self._json({"error": "invalid JSON object"}, 400)
                    return
                try:
                    mid = int(body.get("id", 0))
                except (ValueError, TypeError):
                    self._json({"error": "invalid id"}, 400)
                    return
                if not 1 <= mid <= 2**63 - 1:
                    self._json({"error": "id is required in body"}, 400)
                    return
                # Extract updatable fields (only those present in body)
                updates: dict[str, Any] = {}
                for field in ("title", "text", "tags", "project"):
                    if field in body:
                        updates[field] = body[field]
                if not updates or not all(isinstance(v, str) for v in updates.values()):
                    self._json({"error": "no updatable fields provided"}, 400)
                    return
                result, changed = _update_in_sqlite(mid, updates)
                if result is None or changed is None:
                    self._json({"error": "not found", "id": mid}, 404)
                    return
                # Chroma stores searchable document metadata too; project/tags updates
                # must refresh chunks even when the text embedding itself is unchanged.
                needs_reindex = bool(changed & {"title", "text", "tags", "project"})
                if needs_reindex:
                    try:
                        _unload_mgr.touch()
                    except Exception:
                        pass
                    _index_queue.set()
                self._json(
                    {
                        "updated": True,
                        "id": mid,
                        "changed_fields": sorted(changed),
                        "reindex_queued": needs_reindex,
                        "record": result,
                        "warmup": _warmup_state,
                    }
                )
            else:
                self._json({"error": "not found"}, 404)
        except Exception as e:
            logger.exception(f"PUT {path}: {e}")
            self._json({"error": str(e)}, 500)

    def do_DELETE(self) -> None:
        _touch_request()
        parsed = urlparse(self.path)
        qs = parse_qs(parsed.query)
        path = parsed.path.rstrip("/") or "/"
        try:
            if path == "/delete":
                try:
                    mid = int(qs.get("id", ["0"])[0])
                except ValueError:
                    self._json({"error": "invalid id"}, 400)
                    return
                if not 1 <= mid <= 2**63 - 1:
                    self._json({"error": "missing ?id= parameter"}, 400)
                    return
                ok = _delete_full(mid)
                self._json({"deleted": ok, "id": mid})
            else:
                self._json({"error": "not found"}, 404)
        except Exception as e:
            logger.exception(f"DELETE {path}: {e}")
            self._json({"error": str(e)}, 500)

    def log_message(self, fmt: str, *args: Any) -> None:
        # 避免给 stderr 写太多 (DETACHED_PROCESS 下 stderr 重定向到文件)
        try:
            logger.info(f"{self.client_address[0]} {fmt % args}")
        except Exception:
            pass


# ──────────────────────────────────────────────────────────────
# Daemon lifecycle
# ──────────────────────────────────────────────────────────────
_START_TIME = time.monotonic()
_httpd: ThreadingHTTPServer | None = None


def _self_shutdown_watchdog() -> None:
    """如果 idle_shutdown_seconds 内无请求，daemon 自我退出释放资源。"""
    if DAEMON_IDLE_SHUTDOWN <= 0:
        return
    # 给 daemon 至少 60 秒 grace period (期间没请求也别立刻退)
    time.sleep(60.0)
    check_interval = min(60.0, DAEMON_IDLE_SHUTDOWN / 10.0)
    while True:
        time.sleep(check_interval)
        with _request_lock:
            last = _last_request_at
        idle = time.monotonic() - last if last > 0 else 0
        # 首次启动后还没收到任何请求 → 也按 idle 计时 (last=0 时用 _START_TIME)
        if last == 0:
            idle = time.monotonic() - _START_TIME
        if idle >= DAEMON_IDLE_SHUTDOWN:
            logger.info(f"Daemon idle for {idle:.0f}s (>= {DAEMON_IDLE_SHUTDOWN:.0f}s), self-shutting-down")
            _graceful_shutdown()
            return


def _graceful_shutdown() -> None:
    """优雅停机: shutdown HTTP server → 清理 pidfile → exit。"""
    global _httpd
    try:
        # 停 index worker
        try:
            _index_stop.set()
            _index_queue.set()
        except Exception:
            pass
        # 停 idle-unload watchdog
        try:
            _unload_mgr.stop()
        except Exception:
            pass
        if _httpd is not None:
            _httpd.shutdown()
            _httpd.server_close()
    except Exception:
        pass
    # 删 pidfile
    try:
        if os.path.exists(PIDFILE):
            os.unlink(PIDFILE)
    except Exception:
        pass
    # 给主线程一点时间 cleanup
    time.sleep(0.5)
    os._exit(0)


def _check_port_available(host: str, port: int) -> bool:
    """快速检查端口是否被占用。返回 True 表示可用。

    在 POSIX 上启用 SO_REUSEADDR（与 ThreadingHTTPServer.allow_reuse_address 一致），
    避免刚关闭服务后残留的 TIME_WAIT 连接触发误报 EADDRINUSE，同时仍能可靠检测活跃监听者。
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        if sys.platform != "win32":
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, port))
            return True
        except OSError:
            return False


def _write_pidfile(port: int) -> None:
    try:
        os.makedirs(DATA_DIR, exist_ok=True)
        with open(PIDFILE, "w", encoding="utf-8") as f:
            f.write(f"{os.getpid()}\n{port}\n{int(time.time())}\n")
    except Exception:
        pass


def main() -> None:
    global _httpd, _warmup_state

    if "--daemon" in sys.argv:
        _redirect_daemon_stdio(DATA_DIR)

    port = DAEMON_PORT
    if "--port" in sys.argv:
        port = int(sys.argv[sys.argv.index("--port") + 1])

    # 单例检查: 端口被占用 = 已有 daemon 在跑, 静默退出
    if not _check_port_available(DAEMON_HOST, port):
        logger.info(f"Port {DAEMON_HOST}:{port} already in use — another daemon instance is running. Exiting.")
        sys.exit(0)

    try:
        _httpd = ThreadingHTTPServer((DAEMON_HOST, port), AkariMemHandler)
    except OSError as e:
        # 二次校验 (race: 别人在两次 check 之间抢占了 port)
        logger.info(f"Failed to bind {DAEMON_HOST}:{port}: {e}. Another daemon won the race.")
        sys.exit(0)

    MemoryStore.init_sqlite(DB_PATH)
    if _pending_count():
        _index_queue.set()

    _write_pidfile(port)
    logger.info(f"akari-mem daemon started on http://{DAEMON_HOST}:{port} (pid={os.getpid()})")
    logger.info(
        f"  config: embedding.mode={_emb_mode}, rerank.mode={_rnk_mode}, "
        f"idle_unload={_iu_enabled} ({_iu_timeout:.0f}s), "
        f"idle_shutdown={DAEMON_IDLE_SHUTDOWN:.0f}s"
    )

    # 在拉起后台线程前标记 loading，避免 _index_worker 在 warmup sleep(0.5) 期间
    # 误判为 idle 并同步重复加载模型
    _warmup_state = "loading"

    # 启动后台线程
    threading.Thread(target=_background_warmup, daemon=True, name="warmup").start()
    threading.Thread(target=_index_worker, daemon=True, name="indexer").start()
    if _iu_enabled:
        _register_unload_targets()
        _unload_mgr.start()
        logger.info(f"Idle-unload watchdog started: timeout={_iu_timeout:.0f}s")
    if DAEMON_IDLE_SHUTDOWN > 0:
        threading.Thread(
            target=_self_shutdown_watchdog,
            daemon=True,
            name="self-shutdown",
        ).start()
        logger.info(f"Self-shutdown watchdog: idle_timeout={DAEMON_IDLE_SHUTDOWN:.0f}s")

    # 注册 SIGTERM/SIGINT 处理
    def _on_signal(signum: int, frame: Any) -> None:
        logger.info(f"Received signal {signum}, shutting down")
        threading.Thread(target=_graceful_shutdown, daemon=True).start()

    try:
        signal.signal(signal.SIGTERM, _on_signal)
    except Exception:
        pass
    try:
        signal.signal(signal.SIGINT, _on_signal)
    except Exception:
        pass

    try:
        _httpd.serve_forever()
    except KeyboardInterrupt:
        logger.info("KeyboardInterrupt, shutting down")
    finally:
        _graceful_shutdown()


if __name__ == "__main__":
    main()

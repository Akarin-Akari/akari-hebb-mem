"""
akari-mem daemon HTTP client (thin client side).

Responsibilities:
==================
1. Auto-spawn daemon (`python -m akari_mem.api_server --daemon`) if not running.
2. Provide convenient methods for each MCP tool's HTTP call.
3. Handle daemon restart / recovery (GET-only retry once on connection failure).

Used by server.py (thin MCP client). Pure stdlib (urllib + subprocess).
"""

from __future__ import annotations

import json
import logging
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Sequence
from typing import Any

from akari_mem.env_loader import DEFAULT_DAEMON_HOST, DEFAULT_DAEMON_PORT, resolve_config

logger = logging.getLogger("akari-mem.client")

# Windows process creation flags
_DETACHED_PROCESS = 0x00000008
_CREATE_NEW_PROCESS_GROUP = 0x00000200
_CREATE_NO_WINDOW = 0x08000000


def _get_daemon_python_exe() -> str:
    """
    返回启动 daemon 用的 Python 可执行文件路径。

    Windows: 优先用 pythonw.exe (GUI 子系统, 完全无控制台窗口)。
    python.exe 是控制台子系统, 即使配合 DETACHED_PROCESS 也可能短暂闪现
    或保留一个空 console。pythonw.exe 从根本上就不创建 console。
    """
    if sys.platform == "win32":
        exe_dir = os.path.dirname(sys.executable)
        pythonw = os.path.join(exe_dir, "pythonw.exe")
        if os.path.exists(pythonw):
            return pythonw
    return sys.executable


DEFAULT_HOST = DEFAULT_DAEMON_HOST
DEFAULT_PORT = DEFAULT_DAEMON_PORT
DEFAULT_SPAWN_TIMEOUT = 60.0  # daemon ready 等待
DEFAULT_REQUEST_TIMEOUT = 300.0  # 深度搜索可能 30s+
DEFAULT_HEALTH_TIMEOUT = 2.0  # /health 超时


class SearchRows(list):
    """List subclass carrying search mode and degradation state from daemon headers.

    Remains a plain ``list`` for callers while exposing ``.mode`` (from
    ``X-AHM-Search-Mode``) and ``.degraded`` (from ``X-AHM-Degraded``), even
    when the search result is empty.
    """

    def __init__(
        self,
        rows: Sequence[dict[str, Any]] = (),
        mode: str = "unknown",
        degraded: str | None = None,
    ) -> None:
        super().__init__(rows)
        self.mode: str = mode
        self.degraded: str | None = degraded


class DaemonError(Exception):
    """daemon 调用错误的统一异常。"""


class DaemonClient:
    def __init__(
        self,
        host: str | None = None,
        port: int | None = None,
        spawn_timeout: float = DEFAULT_SPAWN_TIMEOUT,
        request_timeout: float = DEFAULT_REQUEST_TIMEOUT,
        daemon_script: str | None = None,
        auto_spawn: bool = True,
    ) -> None:
        if host is None or port is None:
            resolved_daemon = resolve_config().get("daemon", {})
            if host is None:
                host = str(resolved_daemon.get("host", DEFAULT_HOST))
            if port is None:
                port = int(resolved_daemon.get("port", DEFAULT_PORT))
        self.host = host
        self.port = int(port)
        self.base_url = f"http://{self.host}:{self.port}"
        self.spawn_timeout = float(spawn_timeout)
        self.request_timeout = float(request_timeout)
        self.auto_spawn = bool(auto_spawn)
        # Keep daemon_script attribute for compatibility; _spawn launches via -m akari_mem.api_server
        if daemon_script is None:
            daemon_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "api_server.py")
        self.daemon_script = daemon_script
        self._spawned = False  # 标记本进程是否曾尝试 spawn

    # ──────────────────────────────────────────────────────────
    # 健康检查 + spawn
    # ──────────────────────────────────────────────────────────
    def is_running(self, timeout: float = DEFAULT_HEALTH_TIMEOUT) -> bool:
        """快速检查 daemon 是否响应 /health。"""
        try:
            with socket.create_connection((self.host, self.port), timeout=timeout):
                pass
        except (ConnectionRefusedError, TimeoutError, OSError):
            return False
        try:
            self._request("GET", "/health", timeout=timeout, _retry=False, auto_spawn=False)
            return True
        except Exception:
            return False

    def ensure_running(self, auto_spawn: bool | None = None) -> bool:
        """
        确保 daemon 在运行。如果不在且允许 auto_spawn，spawn 一个新的后台进程。

        多个 thin client 同时 spawn 也安全：第一个抢占 port 成功的 daemon 存活，
        其他 daemon 进程 bind 失败立即退出（见 api_server.py main 函数）。
        """
        should_spawn = self.auto_spawn if auto_spawn is None else bool(auto_spawn)
        if self.is_running():
            return True
        if not should_spawn:
            return False
        self._spawn()
        return self._wait_until_ready(self.spawn_timeout)

    def _spawn(self) -> None:
        """以 DETACHED_PROCESS + pythonw.exe 静默后台启动 daemon (Windows 无窗口)。"""
        python_exe = _get_daemon_python_exe()
        cmd = [python_exe, "-m", "akari_mem.api_server", "--daemon", "--port", str(self.port)]
        logger.info(f"Spawning daemon: {' '.join(cmd)}")

        kwargs: dict[str, Any] = {
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.DEVNULL,
            "close_fds": True,
        }
        if sys.platform == "win32":
            # 四重保险阻止任何窗口/console 弹出:
            # 1. pythonw.exe (GUI 子系统, 根本不要 console)
            # 2. DETACHED_PROCESS (不继承父进程 console)
            # 3. CREATE_NO_WINDOW (即使是 console 进程, 也别显示窗口)
            # 4. STARTUPINFO.SW_HIDE (双重保险, 隐藏任何可能弹出的窗口)
            startup = subprocess.STARTUPINFO()  # type: ignore[attr-defined]
            startup.dwFlags |= subprocess.STARTF_USESHOWWINDOW  # type: ignore[attr-defined]
            startup.wShowWindow = subprocess.SW_HIDE  # type: ignore[attr-defined]
            kwargs["startupinfo"] = startup
            kwargs["creationflags"] = _DETACHED_PROCESS | _CREATE_NEW_PROCESS_GROUP | _CREATE_NO_WINDOW
        else:
            # POSIX: setsid 让子进程独立 session
            kwargs["start_new_session"] = True

        try:
            subprocess.Popen(cmd, **kwargs)
            self._spawned = True
        except Exception as e:
            raise DaemonError(f"Failed to spawn daemon: {e}") from e

    def _wait_until_ready(self, timeout: float) -> bool:
        """轮询 /health 直到 daemon ready 或超时。"""
        deadline = time.monotonic() + timeout
        attempt = 0
        while time.monotonic() < deadline:
            attempt += 1
            if self.is_running(timeout=1.0):
                logger.info(f"Daemon ready after {attempt} attempts")
                return True
            time.sleep(0.5)
        logger.error(f"Daemon did not become ready within {timeout:.0f}s")
        return False

    # ──────────────────────────────────────────────────────────
    # HTTP 调用底层
    # ──────────────────────────────────────────────────────────
    def _url(self, path: str, params: dict[str, Any] | None = None) -> str:
        url = self.base_url + path
        if params:
            # 跳过 None / 空字符串值
            cleaned = {k: v for k, v in params.items() if v is not None and v != ""}
            if cleaned:
                url += "?" + urllib.parse.urlencode(cleaned)
        return url

    def _request(
        self,
        method: str,
        path: str,
        params: dict[str, Any] | None = None,
        body: dict[str, Any] | None = None,
        timeout: float | None = None,
        _retry: bool = True,
        auto_spawn: bool | None = None,
    ) -> Any:
        """通用 HTTP 调用; 仅对幂等 GET 请求在连接失败时尝试 respawn + 重试一次。"""
        timeout = timeout if timeout is not None else self.request_timeout
        should_spawn = self.auto_spawn if auto_spawn is None else bool(auto_spawn)
        method_upper = method.upper()
        url = self._url(path, params)
        data = None
        headers = {"Accept": "application/json"}
        if body is not None:
            data = json.dumps(body, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json; charset=utf-8"
        req = urllib.request.Request(url, data=data, method=method_upper, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read()
                if not raw:
                    return None
                result = json.loads(raw.decode("utf-8"))
                if path == "/deep" and isinstance(result, list):
                    mode = resp.headers.get("X-AHM-Search-Mode", "unknown")
                    degraded = resp.headers.get("X-AHM-Degraded")
                    return SearchRows(result, mode=mode, degraded=degraded)
                return result
        except urllib.error.HTTPError as e:
            # 4xx / 5xx: 读 body 拿错误细节
            try:
                detail = json.loads(e.read().decode("utf-8"))
            except Exception:
                detail = {"error": str(e)}
            raise DaemonError(f"HTTP {e.code} on {method_upper} {path}: {detail}") from e
        except (urllib.error.URLError, ConnectionRefusedError, TimeoutError, OSError) as e:
            # Never retry mutating POST/PUT/DELETE requests to prevent duplicate writes
            if _retry and should_spawn and method_upper == "GET":
                logger.warning(f"Daemon call failed ({e}), attempting to respawn...")
                if self.ensure_running(auto_spawn=True):
                    return self._request(
                        method_upper,
                        path,
                        params=params,
                        body=body,
                        timeout=timeout,
                        _retry=False,
                        auto_spawn=False,
                    )
            raise DaemonError(f"Daemon unreachable on {method_upper} {path}: {e}") from e

    def _get(self, path: str, params: dict[str, Any] | None = None, timeout: float | None = None) -> Any:
        return self._request("GET", path, params=params, timeout=timeout)

    def _post(self, path: str, body: dict[str, Any] | None = None, timeout: float | None = None) -> Any:
        return self._request("POST", path, body=body, timeout=timeout, _retry=False)

    def _delete(self, path: str, params: dict[str, Any] | None = None, timeout: float | None = None) -> Any:
        return self._request("DELETE", path, params=params, timeout=timeout, _retry=False)

    def _put(self, path: str, body: dict[str, Any] | None = None, timeout: float | None = None) -> Any:
        return self._request("PUT", path, body=body, timeout=timeout, _retry=False)

    # ──────────────────────────────────────────────────────────
    # MCP tool 对应的高层 API
    # ──────────────────────────────────────────────────────────
    def health(self) -> dict[str, Any]:
        return self._get("/health", timeout=DEFAULT_HEALTH_TIMEOUT)

    def quick_search(
        self,
        query: str,
        limit: int = 5,
        project: str = "",
        tags: str = "",
    ) -> list[dict[str, Any]]:
        result = self._get(
            "/search",
            params={
                "q": query,
                "limit": limit,
                "project": project,
                "tags": tags,
            },
        )
        return result if isinstance(result, list) else []

    def deep_search(
        self,
        query: str,
        limit: int = 5,
        project: str = "",
        tags: str = "",
        exclude_projects: Sequence[str] | str | None = None,
    ) -> SearchRows:
        params: dict[str, Any] = {
            "q": query,
            "limit": limit,
            "project": project,
            "tags": tags,
        }
        if exclude_projects:
            if isinstance(exclude_projects, str):
                params["exclude_projects"] = exclude_projects
            else:
                cleaned = [p for p in exclude_projects if p]
                if cleaned:
                    params["exclude_projects"] = json.dumps(cleaned, ensure_ascii=False)
        result = self._get("/deep", params=params, timeout=self.request_timeout)
        if isinstance(result, SearchRows):
            return result
        return SearchRows(result if isinstance(result, list) else [])

    def get_memory(self, memory_id: int) -> dict[str, Any] | None:
        try:
            return self._get("/memory", params={"id": memory_id})
        except DaemonError as e:
            if "404" in str(e):
                return None
            raise

    def save_memory(
        self,
        title: str,
        text: str,
        tags: str = "",
        project: str = "",
        source: str = "mcp",
    ) -> dict[str, Any]:
        return self._post(
            "/save",
            body={
                "title": title,
                "text": text,
                "tags": tags,
                "project": project,
                "source": source,
            },
        )

    def list_memories(self, limit: int = 10) -> list[dict[str, Any]]:
        result = self._get("/list", params={"limit": limit})
        return result if isinstance(result, list) else []

    def delete_memory(self, memory_id: int) -> dict[str, Any]:
        return self._delete("/delete", params={"id": memory_id})

    def update_memory(
        self,
        memory_id: int,
        title: str | None = None,
        text: str | None = None,
        tags: str | None = None,
        project: str | None = None,
    ) -> dict[str, Any]:
        """Update an existing memory. Only non-None fields are sent."""
        body: dict[str, Any] = {"id": memory_id}
        if title is not None:
            body["title"] = title
        if text is not None:
            body["text"] = text
        if tags is not None:
            body["tags"] = tags
        if project is not None:
            body["project"] = project
        return self._put("/update", body=body)

    def get_stats(self) -> dict[str, Any]:
        return self._get("/stats")

    def shutdown(self) -> dict[str, Any]:
        return self._post("/shutdown")


# ──────────────────────────────────────────────────────────────
# 模块级单例 (供 server.py 用)
# ──────────────────────────────────────────────────────────────
_client: DaemonClient | None = None


def get_client(config: dict[str, Any] | None = None) -> DaemonClient:
    """获取/构造全局 DaemonClient。配置可来自 config.json 的 daemon section。"""
    global _client
    if _client is not None:
        return _client
    resolved = config if isinstance(config, dict) else resolve_config()
    cfg = resolved.get("daemon", {}) if isinstance(resolved, dict) else {}
    _client = DaemonClient(
        host=cfg.get("host", DEFAULT_HOST),
        port=int(cfg.get("port", DEFAULT_PORT)),
        spawn_timeout=float(cfg.get("spawn_timeout_seconds", DEFAULT_SPAWN_TIMEOUT)),
        request_timeout=float(cfg.get("request_timeout_seconds", DEFAULT_REQUEST_TIMEOUT)),
        auto_spawn=bool(cfg.get("auto_spawn", True)),
    )
    return _client

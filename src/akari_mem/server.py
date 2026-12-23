"""
akari-mem-mcp — MCP memory server entry point (THIN CLIENT 版本).

ROLE (改造后职责):
=================
- 纯 MCP stdio 协议入口 (每个 Claude Code agent 一个独立进程)
- 不加载任何模型, 不持有 store
- 所有数据操作通过 HTTP 转发给 daemon (api_server.py)
- 多个 agent 共享同一个 daemon → 模型只加载一次, VRAM 共享

Usage:
  ahm-kb-mcp                    # MCP stdio thin client (默认)
  ahm-kb-mcp --migrate          # 本地迁移 (一次性, 临时加载 store)
  ahm-kb-mcp --rebuild          # 重建向量索引 (一次性, 临时加载)
  ahm-kb-mcp --rebuild-fts      # 重建 FTS5 索引 (一次性)
  ahm-kb-mcp --test             # 本地快速测试
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
from typing import Any

# ──────────────────────────────────────────────────────────────
# HF offline + sys.path cleanup (thin client 也可能间接 import 这些库)
# ──────────────────────────────────────────────────────────────
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
_SRC_ROOT = os.path.dirname(_PROJECT_ROOT)
if _SRC_ROOT not in sys.path:
    sys.path.insert(0, _SRC_ROOT)

from akari_mem.env_loader import resolve_config, setup  # noqa: E402

setup()

# Remove polluting Python 3.14 paths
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

from mcp.server.fastmcp import FastMCP  # noqa: E402

from akari_mem.daemon_client import DaemonError, get_client  # noqa: E402

# ──────────────────────────────────────────────────────────────
# OS fd 2 redirection (activated inside main() before MCP stdio,
# NOT at import time so unit tests keep pytest stderr capture)
# ──────────────────────────────────────────────────────────────
_stderr_redirected = False


def _redirect_stderr(data_dir: str | None = None) -> None:
    """Redirect OS-level stderr (fd 2) to a log file to prevent MCP stdio pipe deadlocks."""
    global _stderr_redirected
    if _stderr_redirected:
        return
    _stderr_redirected = True
    try:
        target_dir = data_dir or config.get("data_dir") or os.path.join(_PROJECT_ROOT, "data")
        os.makedirs(target_dir, exist_ok=True)
        stderr_log = os.path.join(target_dir, "stderr.log")
        fd = os.open(stderr_log, os.O_WRONLY | os.O_CREAT | os.O_APPEND)
        os.dup2(fd, 2)
        os.close(fd)
        sys.stderr = os.fdopen(2, "w", buffering=1, encoding="utf-8", errors="replace")
        # Re-bind logging StreamHandlers to the redirected stderr stream
        for handler in logging.getLogger().handlers:
            if isinstance(handler, logging.StreamHandler):
                handler.setStream(sys.stderr)
    except Exception:
        pass


# ──────────────────────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────────────────────
def load_config() -> dict[str, Any]:
    return resolve_config()


config = load_config()

logging.basicConfig(
    level=getattr(logging, config.get("log_level", "INFO")),
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stderr)],
)
logger = logging.getLogger("akari-mem-mcp")

# Daemon client singleton (lazy ensure_running on first tool call)
_client = get_client(config)


def _ensure_daemon() -> bool:
    """Lazy ensure daemon running. Called at startup and pre-flight before mutating tools."""
    return _client.ensure_running()


# ──────────────────────────────────────────────────────────────
# MCP Server (preserve FastMCP("akari-mem") and all 8 original tools)
# ──────────────────────────────────────────────────────────────
mcp = FastMCP(
    "akari-mem",
    instructions=(
        "Akari's personal memory system with dual search strategy.\n"
        "- quick_search: instant keyword search (FTS5), use for simple lookups, name/term matching\n"
        "- search_memory: deep hybrid search (vector+keyword+RRF+rerank), use for semantic/complex queries\n"
        "- get_memory(id): fetch full content of a memory by ID (use after search)\n"
        "- save_memory: store important findings\n"
        "- update_memory: modify an existing memory (partial update, only changed fields)\n"
        "- list_memories: see recent entries\n"
        "Prefer quick_search first; escalate to search_memory if results are insufficient.\n"
        "Search returns compact summaries — use get_memory(id) when you need the full text."
    ),
)


def _err_text(prefix: str, e: Exception) -> str:
    return f"{prefix}: {e}"


@mcp.tool()
async def quick_search(query: str, limit: int = 5, project: str = "", tags: str = "") -> str:
    """
    Fast keyword search (FTS5). Millisecond-level, no model loading.
    Best for: exact name matching, specific terms, simple lookups.
    Use this FIRST. Escalate to search_memory if results are poor.

    Args:
        query: Search keywords (space-separated, OR logic)
        limit: Max results (default 5)
        project: Filter by project name (optional)
        tags: Filter by tag keyword (optional)
    """

    def _impl() -> str:
        try:
            rows = _client.quick_search(query, limit=limit, project=project, tags=tags)
        except DaemonError as e:
            return _err_text("[daemon error]", e)
        if not rows:
            return "No keyword matches. Try search_memory for semantic search."
        lines = [f"[quick] Found {len(rows)} matches:\n"]
        for r in rows:
            preview = (r.get("text") or "")[:100].replace("\n", " ")
            tags_str = f"  Tags: {r['tags']}" if r.get("tags") else ""
            lines.append(f"#{r['id']} | {r['title']} | {preview}...{tags_str}")
        return "\n".join(lines)

    return await asyncio.to_thread(_impl)


@mcp.tool()
async def search_memory(query: str, limit: int = 5, project: str = "", tags: str = "") -> str:
    """
    Deep hybrid search: vector(BGE-M3) + keyword(FTS5) + RRF fusion + rerank.
    Takes 5-15s on first call (model loading), ~1-3s after warm-up.
    Best for: semantic/conceptual queries, fuzzy matching, complex questions.

    Args:
        query: Natural language search query
        limit: Max results (default 5)
        project: Filter by project name (optional)
        tags: Filter by tag keyword (optional)
    """

    def _impl() -> str:
        try:
            rows = _client.deep_search(query, limit=limit, project=project, tags=tags)
        except DaemonError as e:
            return _err_text("[daemon error]", e)
        degraded = getattr(rows, "mode", "") == "fts-fallback"
        mode_label = "deep: FTS only, vector unavailable" if degraded else "deep"
        if not rows:
            return "No memories found." + (f" [{mode_label}]" if degraded else "")
        lines = [f"[{mode_label}] Found {len(rows)} memories (use get_memory(id) for full content):\n"]
        for r in rows:
            rrf = r.get("rrf_score", "-")
            preview = (r.get("text") or "")[:100].replace("\n", " ")
            tags_str = f"  tags={r['tags']}" if r.get("tags") else ""
            proj_str = f"  proj={r['project']}" if r.get("project") else ""
            lines.append(f"#{r['id']} [rrf={rrf}] {r['title']}{tags_str}{proj_str}")
            lines.append(f"  {preview}...")
        return "\n".join(lines)

    return await asyncio.to_thread(_impl)


@mcp.tool()
async def get_memory(memory_id: int) -> str:
    """
    Get full content of a memory by ID. Use after search to read complete details.

    Args:
        memory_id: The ID of the memory to retrieve
    """

    def _impl() -> str:
        try:
            row = _client.get_memory(memory_id)
        except DaemonError as e:
            return _err_text("[daemon error]", e)
        if row is None:
            return f"Memory #{memory_id} not found."
        lines = [
            f"=== Memory #{row['id']}: {row['title']} ===",
            row.get("text", ""),
            "",
        ]
        if row.get("tags"):
            lines.append(f"Tags: {row['tags']}")
        if row.get("project"):
            lines.append(f"Project: {row['project']}")
        if row.get("source"):
            lines.append(f"Source: {row['source']}")
        if row.get("created_at"):
            lines.append(f"Created: {row['created_at']}")
        return "\n".join(lines)

    return await asyncio.to_thread(_impl)


@mcp.tool()
async def save_memory(title: str, text: str, tags: str = "", project: str = "") -> str:
    """
    Save a new memory. Automatically embedded for future search.

    Args:
        title: Short descriptive title
        text: Full memory content
        tags: Comma-separated tags (optional)
        project: Project name (optional)
    """

    def _impl() -> str:
        try:
            if not _ensure_daemon():
                return _err_text("[daemon error]", DaemonError(f"Daemon unreachable at {_client.base_url}"))
            result = _client.save_memory(
                title=title,
                text=text,
                tags=tags,
                project=project,
                source="mcp",
            )
        except DaemonError as e:
            return _err_text("[daemon error]", e)
        mid = result.get("id")
        pending = result.get("pending_index", 0)
        warmup = result.get("warmup", "?")
        status = f"Memory saved: #{mid} — {title}"
        if warmup != "ready":
            status += f" (vector indexing queued, models {warmup})"
        elif pending > 1:
            status += f" ({pending} pending index)"
        return status

    return await asyncio.to_thread(_impl)


@mcp.tool()
async def list_memories(limit: int = 10) -> str:
    """
    List the most recent memories.

    Args:
        limit: Number of memories to show (default 10)
    """

    def _impl() -> str:
        try:
            rows = _client.list_memories(limit)
        except DaemonError as e:
            return _err_text("[daemon error]", e)
        if not rows:
            return "No memories stored yet."
        lines = [f"Latest {len(rows)} memories:\n"]
        for r in rows:
            tags_str = f" [{r['tags']}]" if r.get("tags") else ""
            created = (r.get("created_at") or "")[:10]
            lines.append(f"  #{r['id']}: {r['title']}{tags_str} ({created})")
        return "\n".join(lines)

    return await asyncio.to_thread(_impl)


@mcp.tool()
async def delete_memory(memory_id: int) -> str:
    """
    Delete a memory by ID.

    Args:
        memory_id: The ID of the memory to delete
    """

    def _impl() -> str:
        try:
            if not _ensure_daemon():
                return _err_text("[daemon error]", DaemonError(f"Daemon unreachable at {_client.base_url}"))
            result = _client.delete_memory(memory_id)
        except DaemonError as e:
            return _err_text("[daemon error]", e)
        if result.get("deleted"):
            return f"Memory #{memory_id} deleted."
        return f"Memory #{memory_id} not found."

    return await asyncio.to_thread(_impl)


@mcp.tool()
async def update_memory(
    memory_id: int,
    title: str | None = None,
    text: str | None = None,
    tags: str | None = None,
    project: str | None = None,
) -> str:
    """
    Update an existing memory. Only provided fields are modified; omitted fields keep their current values.

    Args:
        memory_id: The ID of the memory to update
        title: New title (optional, omit to keep current)
        text: New text content (optional, omit to keep current)
        tags: New tags (optional, omit to keep current)
        project: New project name (optional, omit to keep current)
    """

    def _impl() -> str:
        fields: dict[str, Any] = {}
        if title is not None:
            fields["title"] = title
        if text is not None:
            fields["text"] = text
        if tags is not None:
            fields["tags"] = tags
        if project is not None:
            fields["project"] = project
        if not fields:
            return "No fields to update. Provide at least one of: title, text, tags, project."
        try:
            if not _ensure_daemon():
                return _err_text("[daemon error]", DaemonError(f"Daemon unreachable at {_client.base_url}"))
            result = _client.update_memory(memory_id, **fields)
        except DaemonError as e:
            if "404" in str(e):
                return f"Memory #{memory_id} not found."
            return _err_text("[daemon error]", e)
        changed = result.get("changed_fields", [])
        reindexed = result.get("reindex_queued", False)
        status = f"Memory #{memory_id} updated."
        if changed:
            status += f" Changed: {', '.join(changed)}."
        else:
            status += " No fields actually changed (values were same)."
        if reindexed:
            status += " Chroma index update queued."
        return status

    return await asyncio.to_thread(_impl)


@mcp.tool()
async def get_stats() -> str:
    """Get memory store statistics: total count, embedding model, projects, etc."""

    def _impl() -> str:
        try:
            s = _client.get_stats()
        except DaemonError as e:
            return _err_text("[daemon error]", e)
        lines = [
            "=== Akari Memory Stats ===",
            f"  Total memories: {s.get('total', 0)}",
            f"  Embedding: {s.get('embedding', 'default')}",
            f"  Rerank: {s.get('rerank', 'none')}",
            f"  Latest: {s.get('latest', 'none')}",
            f"  Warmup: {s.get('warmup', '?')}"
            + (f" (error: {s['warmup_error']})" if s.get("warmup_error") else ""),
            f"  Index queue: {s.get('index_queue_size', 0)} pending",
            f"  Daemon pid: {s.get('pid', '?')}, uptime: {s.get('uptime_seconds', 0)}s",
        ]
        projects = s.get("projects") or {}
        if projects:
            lines.append("  Projects:")
            for proj, cnt in projects.items():
                lines.append(f"    {proj}: {cnt}")
        return "\n".join(lines)

    return await asyncio.to_thread(_impl)


# ──────────────────────────────────────────────────────────────
# CLI commands (本地一次性操作, 不走 daemon)
# ──────────────────────────────────────────────────────────────
_MAINTENANCE_FLAGS = frozenset({"--migrate", "--rebuild", "--rebuild-fts", "rebuild-fts"})


def _local_store() -> Any:
    """临时加载本地 store (仅用于 CLI 子命令)。"""
    from akari_mem.embeddings import create_provider
    from akari_mem.rerank import create_reranker
    from akari_mem.store import MemoryStore

    p = create_provider(config.get("embedding", {}))
    r = create_reranker(config.get("rerank", {}))
    return MemoryStore(data_dir=config["data_dir"], embedding_provider=p, reranker=r)


def run_migrate() -> None:
    """Import from claude-mem. 本地一次性, 不走 daemon。"""
    from akari_mem.migrate import migrate_from_claude_mem

    migrate_from_claude_mem(_local_store())


def run_rebuild() -> None:
    _local_store().rebuild_vectors()


def run_rebuild_fts() -> None:
    _local_store().rebuild_fts()


def run_test() -> None:
    """Quick search test via daemon."""
    queries = ["部署", "数据库初始化", "手册", "测试"]
    if not _ensure_daemon():
        print("Daemon not running, falling back to local store.")
        s = _local_store()
        for q in queries:
            results = s.search(q, 3)
            print(f'Query: "{q}"')
            for r in results:
                print(f"  #{r['id']} [{r.get('distance')}] {r['title'][:50]}")
            print()
        return

    stats = _client.get_stats()
    print(f"Daemon stats: {json.dumps(stats, ensure_ascii=False, indent=2)}\n")
    for q in queries:
        results = _client.deep_search(q, 3)
        print(f'Query: "{q}"')
        for r in results:
            print(f"  #{r['id']} [{r.get('distance')}] {r['title'][:50]}")
        print()


def main(argv: list[str] | None = None) -> None:
    args = sys.argv[1:] if argv is None else list(argv)

    # Guard offline maintenance commands against running daemon
    if set(args) & _MAINTENANCE_FLAGS and _client.is_running():
        raise SystemExit(
            f"Refusing offline maintenance while akari-mem daemon is running at {_client.base_url}. "
            "Stop the daemon first before running --migrate / --rebuild / --rebuild-fts."
        )

    if "--migrate" in args:
        run_migrate()
        return
    if "--rebuild" in args:
        run_rebuild()
        return
    if "--rebuild-fts" in args or "rebuild-fts" in args:
        run_rebuild_fts()
        return
    if "--test" in args:
        run_test()
        return

    # ── Default: MCP stdio thin client ──────────────────────
    # CRITICAL: Always redirect OS fd 2 before starting FastMCP stdio
    _redirect_stderr(config.get("data_dir"))

    # 启动时立即尝试 spawn/连接 daemon (失败也继续, 用户首次 tool call 会再试)
    try:
        if _ensure_daemon():
            logger.info(f"Daemon ready at {_client.base_url}")
        else:
            logger.warning(
                f"Daemon unreachable at {_client.base_url}. Tools will retry on first call."
            )
    except Exception as e:
        logger.warning(f"Daemon ensure failed at startup: {e}. Will retry per-tool.")

    # Start MCP stdio server
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()

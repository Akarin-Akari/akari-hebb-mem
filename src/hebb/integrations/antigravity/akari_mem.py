"""Read-only federated search adapter for ``akari-mem``.

Prefers semantic + FTS5 hybrid search by reusing ``hebb`` daemon's already-loaded
``BAAI/bge-m3`` model via ``POST /api/v1/embed`` and a lightweight incremental
vector cache (``akari_vec_cache.npz``). Falls back cleanly to ``akari-mem``
HTTP ``/deep`` or local SQLite FTS5/LIKE when embedding is unavailable.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from hebb.config.workspace import resolve_workspace
from hebb.utils.service import resolve_base_url

_DEFAULT_AKARI_URL = "http://127.0.0.1:37800"
_DEFAULT_AKARI_DB = Path(
    "/Users/akari/Developer/AI-Tools-Windows-20261103/mcp-akari-mem-mcp/akari-mem-mcp/mac-data/akari-mem.db"
)
_TOKEN_RE = re.compile(r"[A-Za-z0-9_.\-]+|[\u4e00-\u9fff]{2,4}")
_MIN_COSINE_SIM = 0.42
_EMBED_BATCH_SIZE = 4
_MAX_HOOK_INCREMENTAL_EMBED = 8
_MAX_EMBED_CHARS = 500


def _resolve_akari_config() -> tuple[bool, str, Path, Path]:
    """Return ``(enabled, base_url, db_path, cache_path)``."""
    enabled = os.environ.get("HEBB_AKARI_MEM_ENABLED", "1").strip().lower() not in {"0", "false", "no"}
    url = os.environ.get("AKARI_MEM_URL", "").strip()
    db_raw = os.environ.get("AKARI_MEM_DB_PATH", "").strip()

    workspace = resolve_workspace()
    cfg_path = workspace / "hebb.json"
    if cfg_path.is_file():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(cfg, dict):
                if "akari_mem_enabled" in cfg:
                    enabled = bool(cfg["akari_mem_enabled"])
                if not url and isinstance(cfg.get("akari_mem_url"), str):
                    url = cfg["akari_mem_url"].strip()
                if not db_raw and isinstance(cfg.get("akari_mem_db_path"), str):
                    db_raw = cfg["akari_mem_db_path"].strip()
        except (OSError, json.JSONDecodeError):
            pass

    base_url = (url or _DEFAULT_AKARI_URL).rstrip("/")
    db_path = Path(db_raw) if db_raw else _DEFAULT_AKARI_DB
    cache_path = workspace / "akari_vec_cache.npz"
    return enabled, base_url, db_path, cache_path


def _parse_tags(raw_tags: Any) -> list[str]:
    if isinstance(raw_tags, list):
        return [str(t).strip() for t in raw_tags if str(t).strip()]
    if isinstance(raw_tags, str):
        return [t.strip() for t in raw_tags.split(",") if t.strip()]
    return []


def normalize_akari_record(row: dict[str, Any]) -> dict[str, Any]:
    """Convert an ``akari-mem`` record into the shape expected by ``observer`` & ``hooks``."""
    title = str(row.get("title") or "").strip()
    body = str(row.get("text") or row.get("content") or "").strip()
    if title and body and not body.startswith(title):
        content = f"{title}\n{body}"
    else:
        content = body or title

    project = str(row.get("project") or "").strip()
    tags = _parse_tags(row.get("tags"))

    raw_score = row.get("vec_score")
    if raw_score is None:
        raw_score = row.get("rerank_score")
    if raw_score is None:
        raw_score = row.get("rrf_score")
    score = float(raw_score) if isinstance(raw_score, (int, float)) else 0.60

    return {
        "score": score,
        "relevance_score": score,
        "source_system": "akari-mem",
        "memory": {
            "id": f"akari:{row.get('id', '')}",
            "partition_id": "akari_mem",
            "content": content,
            "tags": tags,
            "project": project,
            "metadata": {
                "source_db": "akari-mem",
                "project": project,
                "extra": {"original_project": project} if project else {},
            },
        },
    }


def _extract_terms(query: str) -> list[str]:
    """Extract ASCII identifiers and short CJK chunks for FTS5 / LIKE fallback."""
    seen: set[str] = set()
    terms: list[str] = []
    for tok in _TOKEN_RE.findall(query):
        low = tok.lower()
        if low in seen or len(low) < 2:
            continue
        seen.add(low)
        terms.append(tok)
        if len(terms) >= 6:
            break
    return terms


def _l2_normalize(arr: np.ndarray) -> np.ndarray:
    if arr.size == 0:
        return arr.astype(np.float32)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return (arr / norms).astype(np.float32)


def _fetch_hebb_embeddings(hebb_url: str, texts: list[str], timeout: float) -> np.ndarray | None:
    if not texts:
        return None
    try:
        resp = httpx.post(
            f"{hebb_url.rstrip('/')}/api/v1/embed",
            json={"texts": [t[:_MAX_EMBED_CHARS] for t in texts]},
            timeout=timeout,
        )
        resp.raise_for_status()
        embs = resp.json().get("embeddings")
        if not isinstance(embs, list) or len(embs) != len(texts):
            return None
        return _l2_normalize(np.asarray(embs, dtype=np.float32))
    except Exception:
        return None


def _load_cache(cache_path: Path) -> tuple[dict[int, tuple[str, np.ndarray]], int]:
    if not cache_path.is_file():
        return {}, 0
    try:
        with np.load(cache_path, allow_pickle=False) as data:
            ids = data["ids"]
            updated_at = data["updated_at"]
            vectors = data["vectors"]
            if len(ids) == 0:
                return {}, 0
            mapping = {
                int(ids[i]): (str(updated_at[i]), vectors[i])
                for i in range(len(ids))
            }
            return mapping, int(vectors.shape[1])
    except Exception:
        return {}, 0


def _save_cache(cache_path: Path, mapping: dict[int, tuple[str, np.ndarray]]) -> None:
    if not mapping:
        return
    ordered_ids = sorted(mapping.keys())
    ids_arr = np.asarray(ordered_ids, dtype=np.int64)
    upd_arr = np.asarray([mapping[mid][0] for mid in ordered_ids], dtype=str)
    vec_arr = np.vstack([mapping[mid][1] for mid in ordered_ids]).astype(np.float32)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_suffix(".tmp.npz")
    with open(tmp_path, "wb") as f:
        np.savez(f, ids=ids_arr, updated_at=upd_arr, vectors=vec_arr)
    os.replace(tmp_path, cache_path)


def _open_ro_sqlite(db_path: Path) -> sqlite3.Connection | None:
    if not db_path.is_file():
        return None
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=1.0)
        conn.row_factory = sqlite3.Row
        return conn
    except sqlite3.Error:
        return None


def sync_akari_vector_cache(
    db_path: Path,
    cache_path: Path,
    hebb_url: str,
    *,
    timeout: float = 5.0,
    max_new: int | None = _MAX_HOOK_INCREMENTAL_EMBED,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Incrementally sync ``akari-mem`` vectors using ``hebb``'s ``bge-m3`` endpoint.

    Returns ``(ids_array, normalized_vectors_matrix)`` or ``None`` if unavailable.
    """
    conn = _open_ro_sqlite(db_path)
    if conn is None:
        return None
    try:
        rows = conn.execute(
            "SELECT id, title, text, project, tags, updated_at FROM memories ORDER BY id"
        ).fetchall()
    except sqlite3.Error:
        return None
    finally:
        conn.close()

    if not rows:
        return None

    cached, _ = _load_cache(cache_path)
    live_ids = {int(r["id"]) for r in rows}
    stale = [mid for mid in list(cached.keys()) if mid not in live_ids]
    changed = False
    for mid in stale:
        cached.pop(mid, None)
        changed = True

    to_embed: list[tuple[int, str, str]] = []
    for r in rows:
        mid = int(r["id"])
        upd = str(r["updated_at"] or "")
        entry = cached.get(mid)
        if entry is not None and entry[0] == upd:
            continue
        title = str(r["title"] or "").strip()
        body = str(r["text"] or "").strip()
        doc_text = f"{title}\n{body}" if title and body and not body.startswith(title) else (body or title)
        if doc_text:
            to_embed.append((mid, upd, doc_text))

    if to_embed:
        if max_new is not None and len(to_embed) > max_new:
            to_embed = to_embed[:max_new]
        for start in range(0, len(to_embed), _EMBED_BATCH_SIZE):
            batch = to_embed[start : start + _EMBED_BATCH_SIZE]
            vecs = _fetch_hebb_embeddings(hebb_url, [item[2] for item in batch], timeout=timeout)
            if vecs is None:
                break
            for idx, (mid, upd, _) in enumerate(batch):
                cached[mid] = (upd, vecs[idx])
            changed = True

    if changed and cached:
        try:
            _save_cache(cache_path, cached)
        except OSError:
            pass

    if not cached:
        return None
    ordered_ids = sorted(cached.keys())
    return (
        np.asarray(ordered_ids, dtype=np.int64),
        np.vstack([cached[mid][1] for mid in ordered_ids]).astype(np.float32),
    )


def _search_sqlite(db_path: Path, query: str, limit: int) -> list[dict[str, Any]]:
    conn = _open_ro_sqlite(db_path)
    if conn is None:
        return []
    terms = _extract_terms(query)
    if not terms:
        conn.close()
        return []

    try:
        fts_query = " OR ".join(f'"{t.replace(chr(34), "")}"' for t in terms)
        rows = conn.execute(
            "SELECT m.id, m.title, m.text, m.tags, m.project, m.source "
            "FROM memories m JOIN memories_fts f ON m.id = f.rowid "
            "WHERE memories_fts MATCH ? ORDER BY rank LIMIT ?",
            (fts_query, limit),
        ).fetchall()
        if rows:
            return [dict(r) for r in rows]

        clauses = " OR ".join("(m.title LIKE ? OR m.text LIKE ? OR m.tags LIKE ?)" for _ in terms)
        params: list[Any] = []
        for t in terms:
            like = f"%{t}%"
            params.extend([like, like, like])
        params.append(limit)
        rows = conn.execute(
            f"SELECT m.id, m.title, m.text, m.tags, m.project, m.source "
            f"FROM memories m WHERE {clauses} ORDER BY m.id DESC LIMIT ?",
            params,
        ).fetchall()
        return [dict(r) for r in rows]
    except sqlite3.Error:
        return []
    finally:
        conn.close()


def _fetch_rows_by_ids(db_path: Path, ids: list[int]) -> dict[int, dict[str, Any]]:
    if not ids:
        return {}
    conn = _open_ro_sqlite(db_path)
    if conn is None:
        return {}
    try:
        placeholders = ",".join("?" for _ in ids)
        rows = conn.execute(
            f"SELECT id, title, text, tags, project, source FROM memories WHERE id IN ({placeholders})",
            ids,
        ).fetchall()
        return {int(r["id"]): dict(r) for r in rows}
    except sqlite3.Error:
        return {}
    finally:
        conn.close()


def _search_vector_hybrid(
    db_path: Path,
    cache_path: Path,
    hebb_url: str,
    query: str,
    limit: int,
    timeout: float,
) -> list[dict[str, Any]] | None:
    """Semantic search via ``hebb``'s ``bge-m3`` + RRF blend with FTS5 keyword hits."""
    q_arr = _fetch_hebb_embeddings(hebb_url, [query], timeout=timeout)
    if q_arr is None:
        return None
    cache_data = sync_akari_vector_cache(db_path, cache_path, hebb_url, timeout=timeout)
    if cache_data is None:
        return None

    ids_arr, vec_matrix = cache_data
    sims = vec_matrix @ q_arr[0]
    top_k = min(limit * 3, len(sims))
    top_idx = np.argpartition(sims, -top_k)[-top_k:]
    top_idx = top_idx[np.argsort(sims[top_idx])[::-1]]

    vec_hits: list[tuple[int, float]] = [
        (int(ids_arr[i]), float(sims[i]))
        for i in top_idx
        if float(sims[i]) >= _MIN_COSINE_SIM
    ]
    kw_rows = _search_sqlite(db_path, query, limit * 2)

    rrf_k = 60.0
    rrf_scores: dict[int, float] = {}
    sim_by_id: dict[int, float] = {}
    row_by_id: dict[int, dict[str, Any]] = {}

    for rank, (mid, sim) in enumerate(vec_hits):
        rrf_scores[mid] = rrf_scores.get(mid, 0.0) + 1.5 / (rrf_k + rank + 1)
        sim_by_id[mid] = sim

    for rank, r in enumerate(kw_rows):
        mid = int(r["id"])
        rrf_scores[mid] = rrf_scores.get(mid, 0.0) + 1.0 / (rrf_k + rank + 1)
        row_by_id[mid] = r

    if not rrf_scores:
        return []

    ranked_ids = sorted(rrf_scores.keys(), key=lambda mid: rrf_scores[mid], reverse=True)[:limit]
    missing_ids = [mid for mid in ranked_ids if mid not in row_by_id]
    row_by_id.update(_fetch_rows_by_ids(db_path, missing_ids))

    merged_rows: list[dict[str, Any]] = []
    for mid in ranked_ids:
        row = row_by_id.get(mid)
        if row is None:
            continue
        enriched = dict(row)
        if mid in sim_by_id:
            enriched["vec_score"] = round(sim_by_id[mid], 4)
        merged_rows.append(enriched)
    return merged_rows


def _search_http(base_url: str, query: str, limit: int, timeout: float) -> list[dict[str, Any]] | None:
    try:
        resp = httpx.get(
            f"{base_url}/deep",
            params={"q": query, "limit": limit},
            timeout=timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        if isinstance(data, list):
            return [r for r in data if isinstance(r, dict)]
    except Exception:
        return None
    return None


def search_akari_mem(
    query: str,
    *,
    limit: int = 3,
    http_timeout: float = 2.0,
    hebb_url: str | None = None,
) -> list[dict[str, Any]]:
    """Query ``akari-mem`` (read-only), preferring ``hebb``-powered semantic search."""
    if not query.strip():
        return []
    enabled, base_url, db_path, cache_path = _resolve_akari_config()
    if not enabled:
        return []

    embed_base = (hebb_url or resolve_base_url()).rstrip("/")
    raw_rows = _search_vector_hybrid(db_path, cache_path, embed_base, query, limit, http_timeout)
    if raw_rows is None:
        raw_rows = _search_http(base_url, query, limit, http_timeout)
    if raw_rows is None:
        raw_rows = _search_sqlite(db_path, query, limit)

    return [normalize_akari_record(r) for r in raw_rows[:limit] if r]

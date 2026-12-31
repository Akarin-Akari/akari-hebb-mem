"""
Dual-engine memory store: SQLite (structured) + ChromaDB (vector).

Write operations commit to SQLite + FTS5 with a durable pending outbox table
and sync to ChromaDB via flush_index(). Read operations use the appropriate
engine:
- Semantic search → ChromaDB + SQLite verification
- List/filter/stats/keyword → SQLite (thread-local query_only reader)

FTS5 indexing uses jieba pre-tokenization for CJK support.
Legacy FTS auto-triggers are removed; FTS5 is managed manually in Python.
"""

from __future__ import annotations

import logging
import os
import sqlite3
import threading
import weakref
from collections.abc import Sequence
from contextlib import closing, nullcontext
from datetime import datetime, timezone
from typing import Any

from akari_mem.tokenizer import tokenize_for_fts, tokenize_query

logger = logging.getLogger("akari-mem.store")

# Default data directory (next to this file)
DEFAULT_DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def _trace(msg: str) -> None:
    """Append a timestamped line to data/warmup.log so we can pinpoint hangs
    even when stdio is broken. Same file as the Step 1/2/3 markers."""
    try:
        import time as _t

        _log_path = os.path.join(DEFAULT_DATA_DIR, "warmup.log")
        with open(_log_path, "a", encoding="utf-8") as f:
            f.write(f"[{_t.strftime('%H:%M:%S')}] [store] {msg}\n")
            f.flush()
    except Exception:
        pass


class _Reader:
    """Thread-local read-only SQLite connection (PRAGMA query_only=ON)."""

    def __init__(self, path: str) -> None:
        self.db = sqlite3.connect(path, check_same_thread=False)
        weakref.finalize(self, self.db.close)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA busy_timeout=5000")
        self.db.execute("PRAGMA query_only=ON")


class MemoryStore:
    """Dual-engine memory store: SQLite + ChromaDB + optional Rerank."""

    def __init__(self, data_dir: str = DEFAULT_DATA_DIR, embedding_provider=None, reranker=None):
        self._index_lock = threading.Lock()
        self._readers = threading.local()
        self.data_dir = data_dir
        os.makedirs(data_dir, exist_ok=True)

        self.db_path = os.path.join(data_dir, "akari-mem.db")
        self.chroma_dir = os.path.join(data_dir, "chroma")

        # Embedding
        from akari_mem.embeddings import ChromaEmbeddingAdapter, DefaultEmbeddingProvider

        self._provider = embedding_provider or DefaultEmbeddingProvider()
        self._chroma_ef = ChromaEmbeddingAdapter(self._provider)

        # Reranker (optional)
        self._reranker = reranker

        # Init
        _trace("Step 3a: _init_sqlite start")
        self._init_sqlite()
        _trace("Step 3a: _init_sqlite done")
        _trace("Step 3b: _init_chroma start")
        self._init_chroma()
        _trace("Step 3b: _init_chroma done")
        rerank_info = f" | rerank={self._reranker.model_name}" if self._reranker else ""
        _trace("Step 3c: probing provider.dimension (may trigger model _load)")
        _dim = self._provider.dimension
        _trace(f"Step 3c: dimension={_dim} done")
        logger.info(f"MemoryStore ready: {self.db_path} | embedding={self._provider.model_name} ({_dim}d){rerank_info}")

    # ── SQLite ──────────────────────────────────────────────

    @staticmethod
    def init_sqlite(path: str) -> None:
        """Initialize SQLite schema, FTS5 table, metadata table, and pending outbox triggers."""
        parent = os.path.dirname(os.path.abspath(path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        db = sqlite3.connect(path)
        try:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA busy_timeout=5000")
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    id          INTEGER PRIMARY KEY AUTOINCREMENT,
                    title       TEXT NOT NULL,
                    text        TEXT NOT NULL,
                    tags        TEXT DEFAULT '',
                    project     TEXT DEFAULT '',
                    source      TEXT DEFAULT 'manual',
                    created_at  TEXT NOT NULL,
                    updated_at  TEXT NOT NULL
                )
                """
            )
            # FTS5 index for keyword search (managed manually with jieba tokenization)
            db.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts
                USING fts5(title, text, tags, content='memories', content_rowid='id')
                """
            )
            # Drop legacy auto-triggers (jieba tokenization requires Python-layer control)
            db.executescript(
                """
                DROP TRIGGER IF EXISTS memories_ai;
                DROP TRIGGER IF EXISTS memories_ad;
                DROP TRIGGER IF EXISTS memories_au;
                """
            )
            # Metadata table for tracking embedding model
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS meta (
                    key   TEXT PRIMARY KEY,
                    value TEXT
                )
                """
            )
            # Durable outbox table tracking pending ChromaDB vector sync revisions
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS pending (
                    id       INTEGER PRIMARY KEY,
                    revision INTEGER NOT NULL DEFAULT 1
                )
                """
            )
            for action, ref in (("INSERT", "NEW"), ("UPDATE", "NEW"), ("DELETE", "OLD")):
                db.execute(
                    f"""
                    CREATE TRIGGER IF NOT EXISTS pending_{action} AFTER {action} ON memories
                    BEGIN
                        INSERT INTO pending(id, revision) VALUES ({ref}.id, 1)
                        ON CONFLICT(id) DO UPDATE SET revision = pending.revision + 1;
                    END
                    """
                )
            db.commit()
        finally:
            db.close()

    def _init_sqlite(self) -> None:
        self.init_sqlite(self.db_path)

    def _db(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.db_path)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA busy_timeout=5000")
        return db

    def _reader(self) -> sqlite3.Connection:
        """Return the calling thread's read-only SQLite connection."""
        if not hasattr(self._readers, "owner"):
            self._readers.owner = _Reader(self.db_path)
        return self._readers.owner.db

    # ── ChromaDB ────────────────────────────────────────────

    def _init_chroma(self) -> None:
        _trace("  3b.1: import chromadb")
        import chromadb

        _trace("  3b.2: PersistentClient() (may hang on telemetry/WAL)")
        self._chroma_client = chromadb.PersistentClient(path=self.chroma_dir)
        _trace("  3b.2: PersistentClient done")

        # Check if existing collection uses different model
        _trace("  3b.3: _get_meta(embedding_model)")
        existing_model = self._get_meta("embedding_model")
        current_model = self._provider.model_name

        if existing_model and existing_model != current_model:
            logger.warning(
                f"Embedding model changed: {existing_model} → {current_model}. "
                f"Deleting old collection (dimension may have changed)."
            )
            with closing(self._db()) as db, db:
                # WHERE true disambiguates SQLite UPSERT ON CONFLICT from JOIN ON syntax
                db.execute(
                    "INSERT INTO pending(id, revision) "
                    "SELECT id, 1 FROM memories WHERE true "
                    "ON CONFLICT(id) DO UPDATE SET revision = pending.revision + 1"
                )
            try:
                self._chroma_client.delete_collection("akari_memories")
                logger.info("Old ChromaDB collection deleted.")
            except Exception:
                pass

        _trace("  3b.4: get_or_create_collection (may probe embedding_function)")
        self._collection = self._chroma_client.get_or_create_collection(
            name="akari_memories",
            embedding_function=self._chroma_ef,
            metadata={"hnsw:space": "cosine"},
        )
        _trace("  3b.4: get_or_create_collection done")

        self._set_meta("embedding_model", current_model)

    # ── Meta helpers ────────────────────────────────────────

    def _get_meta(self, key: str) -> str | None:
        row = self._reader().execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return row["value"] if row else None

    def _set_meta(self, key: str, value: str) -> None:
        with closing(self._db()) as db, db:
            db.execute(
                "INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)",
                (key, value),
            )

    # ── Public API ──────────────────────────────────────────

    def save_sqlite_only(
        self,
        title: str,
        text: str,
        tags: str = "",
        project: str = "",
        source: str = "manual",
    ) -> int:
        """Save a memory to SQLite + FTS5 only (trigger records pending outbox entry)."""
        now = datetime.now(timezone.utc).isoformat()
        with closing(self._db()) as db, db:
            cur = db.execute(
                "INSERT INTO memories (title, text, tags, project, source, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (title, text, tags, project, source, now, now),
            )
            assert cur.lastrowid is not None
            mem_id = int(cur.lastrowid)
            # Sync FTS5 index with jieba-tokenized text
            self._fts_insert(db, mem_id, title, text, tags)
        return mem_id

    def flush_index(self, batch_size: int = 32) -> int:
        """Sync pending SQLite changes to ChromaDB and conditionally acknowledge revisions.

        Args:
            batch_size: Number of pending outbox entries processed per batch.

        Returns:
            Total number of pending entries flushed (including delete tombstones).
        """
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")

        with self._index_lock:
            return self._flush_index_locked(batch_size=batch_size)

    def _flush_index_locked(self, batch_size: int = 32) -> int:
        """Flush pending outbox entries to ChromaDB. Caller must hold self._index_lock."""
        from akari_mem.chunker import chunk_text

        flushed = 0
        db = self._db()
        try:
            while True:
                items = db.execute(
                    "SELECT id, revision FROM pending ORDER BY id LIMIT ?",
                    (batch_size,),
                ).fetchall()
                if not items:
                    break

                batch_ids: list[str] = []
                batch_docs: list[str] = []
                batch_metas: list[dict[str, Any]] = []
                ack_pairs: list[tuple[int, Any]] = []

                for item in items:
                    mid = int(item["id"])
                    rev = item["revision"]
                    row = db.execute("SELECT * FROM memories WHERE id = ?", (mid,)).fetchone()

                    try:
                        self._collection.delete(where={"sqlite_id": mid})
                    except Exception:
                        # Fallback for legacy single-chunk documents without sqlite_id metadata.
                        # Do not swallow fallback errors: propagate so pending rows/tombstones
                        # stay unacknowledged and are retried on the next flush.
                        logger.warning(
                            "ChromaDB delete by sqlite_id=%s failed; falling back to id delete",
                            mid,
                            exc_info=True,
                        )
                        self._collection.delete(ids=[f"mem_{mid}"])

                    if row:
                        document = f"{row['title']}\n{row['text']}"
                        chunks = chunk_text(document) or [document]
                        prefix = f"mem_{mid}"
                        ids = [prefix] if len(chunks) == 1 else [f"{prefix}_chunk_{i}" for i in range(len(chunks))]
                        base_meta = {
                            "sqlite_id": mid,
                            "title": row["title"][:200],
                            "tags": row["tags"] or "",
                            "project": row["project"] or "",
                            "source": row["source"] or "",
                            "total_chunks": len(chunks),
                        }
                        batch_ids.extend(ids)
                        batch_docs.extend(chunks)
                        batch_metas.extend({**base_meta, "chunk_index": i} for i in range(len(chunks)))

                    ack_pairs.append((mid, rev))

                if batch_ids:
                    self._collection.add(
                        ids=batch_ids,
                        documents=batch_docs,
                        metadatas=batch_metas,
                    )

                # Conditionally delete only rows whose revision did not advance mid-flush
                with db:
                    for mid, rev in ack_pairs:
                        cur = db.execute(
                            "DELETE FROM pending WHERE id = ? AND revision = ?",
                            (mid, rev),
                        )
                        flushed += cur.rowcount
        finally:
            db.close()

        return flushed

    def save(
        self,
        title: str,
        text: str,
        tags: str = "",
        project: str = "",
        source: str = "manual",
    ) -> int:
        """Save a memory to both SQLite and ChromaDB. Returns the new ID."""
        mem_id = self.save_sqlite_only(
            title=title,
            text=text,
            tags=tags,
            project=project,
            source=source,
        )
        self.flush_index()
        logger.info(f"Saved memory #{mem_id}: {title[:40]}")
        return mem_id

    def deep_search(
        self,
        query: str,
        limit: int = 5,
        project: str | None = None,
        tags: str | None = None,
        projects: Sequence[str] | None = None,
        exclude_projects: Sequence[str] | None = None,
        inference_lock: threading.Lock | None = None,
    ) -> list[dict[str, Any]]:
        """
        Hybrid search: vector + FTS5 keyword, merged via RRF.
        If reranker is configured, re-scores the merged list (with RRF fallback on error).
        Supports optional project, projects, exclude_projects, and case-insensitive tag filtering.

        Returns list of memory dicts sorted by relevance.
        """
        if projects is not None and len(projects) == 0:
            return []

        project_set = set(projects) if projects is not None else None
        exclude_set = set(exclude_projects) if exclude_projects else set()

        # Adaptive pool for Apple Silicon MPS / CUDA vs CPU:
        # - On Metal MPS / CUDA GPU: fetch max(limit * 5, 25) per arm (parallel batch FP16).
        # - On CPU fallback: fetch max(limit * 3, 15) per arm (+50% recall vs legacy 10).
        rnk_dev = getattr(self._reranker, "_resolve_device", lambda: "cpu")()
        fetch_k = max(limit * 5, 25) if rnk_dev in ("mps", "cuda") else max(limit * 3, 15)

        # Build ChromaDB where filter for metadata pre-filtering
        chroma_where: dict[str, Any] | None = None
        where_clauses: list[dict[str, Any]] = []
        if projects is not None:
            where_clauses.append({"project": {"$in": list(projects)}})
        if project:
            where_clauses.append({"project": project})
        if exclude_projects:
            where_clauses.append({"project": {"$nin": list(exclude_projects)}})
        if tags:
            # Pre-filter IDs in SQLite using instr(lower(tags), lower(?)) > 0 so
            # SQL LIKE wildcards ('_', '%') are treated literally and case-insensitively.
            tag_sql = "SELECT id FROM memories WHERE instr(lower(tags), lower(?)) > 0"
            tag_params: list[Any] = [tags]
            if projects is not None:
                tag_sql += " AND project IN (" + ",".join("?" * len(projects)) + ")"
                tag_params.extend(projects)
            if project:
                tag_sql += " AND project = ?"
                tag_params.append(project)
            if exclude_projects:
                tag_sql += " AND project NOT IN (" + ",".join("?" * len(exclude_projects)) + ")"
                tag_params.extend(exclude_projects)
            matches = self._reader().execute(tag_sql, tag_params).fetchall()
            where_clauses.append({"sqlite_id": {"$in": [row[0] for row in matches] or [-1]}})

        if len(where_clauses) == 1:
            chroma_where = where_clauses[0]
        elif len(where_clauses) > 1:
            chroma_where = {"$and": where_clauses}

        # ── Stage 1a: Vector recall ────────────────────────
        vector_results: list[dict[str, Any]] = []
        if self._reader().execute("SELECT 1 FROM memories LIMIT 1").fetchone():
            with inference_lock if inference_lock is not None else nullcontext():
                query_vec = self._provider.embed([query])[0]
            query_kwargs: dict[str, Any] = {
                "query_embeddings": [query_vec],
                "n_results": fetch_k * 2,
            }
            if chroma_where:
                query_kwargs["where"] = chroma_where
            vr = self._collection.query(**query_kwargs)
            if vr["ids"] and vr["ids"][0] and vr["metadatas"]:
                db = self._reader()
                # Chunk dedup: keep best distance per sqlite_id
                seen_ids: dict[int, float] = {}  # sqlite_id -> best_distance
                candidates: list[dict[str, Any]] = []
                for i, _cid in enumerate(vr["ids"][0]):
                    meta = vr["metadatas"][0][i]
                    raw_id = meta.get("sqlite_id") if meta else None
                    if not isinstance(raw_id, int):
                        continue
                    sqlite_id = raw_id
                    distance = vr["distances"][0][i] if vr["distances"] else None
                    # Dedup: only keep the chunk with smallest distance
                    if sqlite_id in seen_ids:
                        if distance is not None and distance < seen_ids[sqlite_id]:
                            seen_ids[sqlite_id] = distance
                            candidates = [c for c in candidates if c["id"] != sqlite_id]
                        else:
                            continue
                    else:
                        seen_ids[sqlite_id] = distance if distance is not None else float("inf")

                    # Exclude stale pending items and re-verify project & tags from SQLite
                    row = db.execute(
                        "SELECT * FROM memories WHERE id=? AND id NOT IN (SELECT id FROM pending)"
                        + (" AND instr(lower(tags), lower(?)) > 0" if tags else ""),
                        (sqlite_id, tags) if tags else (sqlite_id,),
                    ).fetchone()
                    if (
                        row
                        and (project_set is None or row["project"] in project_set)
                        and (not project or row["project"] == project)
                        and (not exclude_set or row["project"] not in exclude_set)
                    ):
                        candidates.append(
                            {
                                "id": row["id"],
                                "title": row["title"],
                                "text": row["text"],
                                "tags": row["tags"],
                                "project": row["project"],
                                "source": row["source"],
                                "created_at": row["created_at"],
                                "distance": round(distance, 4) if distance is not None else None,
                            }
                        )
                vector_results = candidates[:fetch_k]

        # ── Stage 1b: Keyword recall (FTS5) ────────────────
        keyword_results = self._keyword_search_safe(
            query,
            fetch_k,
            project=project,
            tags=tags,
            projects=projects,
            exclude_projects=exclude_projects,
        )

        # ── Stage 2: RRF Fusion ────────────────────────────
        merged = self._rrf_fusion(vector_results, keyword_results, k=60)

        # ── Stage 3: Rerank (if enabled, graceful RRF fallback) ─
        # Cap rerank pool to fetch_k (25 on MPS/CUDA, 15 on CPU) instead of the
        # full 2*fetch_k RRF union so cross-encoder latency stays bounded.
        if self._reranker and merged:
            try:
                rerank_pool = merged[:fetch_k]
                with inference_lock if inference_lock is not None else nullcontext():
                    merged = self._reranker.rerank(query, rerank_pool, top_k=limit)
            except Exception:
                logger.exception("Reranker unavailable; retaining RRF order")
            logger.debug(f"Reranked → {len(merged)} results")

        return merged[:limit]

    def search(
        self,
        query: str,
        limit: int = 5,
        project: str | None = None,
        tags: str | None = None,
        projects: Sequence[str] | None = None,
        exclude_projects: Sequence[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Alias for deep_search() preserving backward compatibility."""
        return self.deep_search(
            query=query,
            limit=limit,
            project=project,
            tags=tags,
            projects=projects,
            exclude_projects=exclude_projects,
        )

    # ── FTS5 manual sync (jieba tokenization) ───────────────

    @staticmethod
    def _fts_insert(db: sqlite3.Connection, mem_id: int, title: str, text: str, tags: str) -> None:
        """Insert jieba-tokenized content into FTS5 index."""
        tok_title = tokenize_for_fts(title)
        tok_text = tokenize_for_fts(text)
        # tags are comma-separated ASCII-ish, no need for jieba
        db.execute(
            "INSERT INTO memories_fts(rowid, title, text, tags) VALUES (?, ?, ?, ?)",
            (mem_id, tok_title, tok_text, tags),
        )

    @staticmethod
    def _fts_delete(db: sqlite3.Connection, mem_id: int, title: str, text: str, tags: str) -> None:
        """Remove entry from FTS5 index (content-sync requires matching values)."""
        tok_title = tokenize_for_fts(title)
        tok_text = tokenize_for_fts(text)
        db.execute(
            "INSERT INTO memories_fts(memories_fts, rowid, title, text, tags) VALUES ('delete', ?, ?, ?, ?)",
            (mem_id, tok_title, tok_text, tags),
        )

    def _keyword_search_safe(
        self,
        query: str,
        limit: int = 10,
        project: str | None = None,
        tags: str | None = None,
        projects: Sequence[str] | None = None,
        exclude_projects: Sequence[str] | None = None,
    ) -> list[dict[str, Any]]:
        """
        FTS5 keyword search with jieba tokenization and graceful fallback.
        Query is tokenized with jieba before MATCH for CJK compatibility.
        Supports optional project/projects/exclude_projects/tags pre-filtering.
        """
        if projects is not None and len(projects) == 0:
            return []

        db = self._reader()

        # Tokenize query with jieba for CJK support
        tokenized_query = tokenize_query(query)

        # Build optional SQL WHERE clause for metadata filtering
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

        try:
            rows = db.execute(base_sql, (tokenized_query, *extra_params, limit)).fetchall()
        except Exception:
            # FTS5 syntax error — try splitting into OR terms
            try:
                terms = [t.strip() for t in tokenized_query.split() if t.strip()]
                fts_query = " OR ".join(f'"{t}"' for t in terms)
                rows = db.execute(base_sql, (fts_query, *extra_params, limit)).fetchall()
            except Exception:
                rows = []
        return [dict(r) for r in rows]

    @staticmethod
    def _rrf_fusion(
        vector_results: list[dict[str, Any]],
        keyword_results: list[dict[str, Any]],
        k: int = 60,
    ) -> list[dict[str, Any]]:
        """
        Reciprocal Rank Fusion: merge two ranked lists.
        RRF score = sum(1 / (k + rank)) for each list the item appears in.
        Higher score = more relevant.
        """
        scores: dict[int, float] = {}
        docs: dict[int, dict[str, Any]] = {}

        # Score vector results
        for rank, doc in enumerate(vector_results):
            mid = doc["id"]
            scores[mid] = scores.get(mid, 0.0) + 1.0 / (k + rank + 1)
            docs[mid] = doc

        # Score keyword results
        for rank, doc in enumerate(keyword_results):
            mid = doc["id"]
            scores[mid] = scores.get(mid, 0.0) + 1.0 / (k + rank + 1)
            if mid not in docs:
                doc["distance"] = None  # no vector distance for keyword-only hits
                docs[mid] = doc

        # Sort by RRF score descending
        ranked_ids = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)

        result = []
        for mid in ranked_ids:
            d = docs[mid].copy()
            d["rrf_score"] = round(scores[mid], 6)
            result.append(d)

        return result

    def keyword_search(
        self,
        query: str,
        limit: int = 10,
        project: str | None = None,
        tags: str | None = None,
        projects: Sequence[str] | None = None,
        exclude_projects: Sequence[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Public keyword search (for MCP tool or direct use)."""
        return self._keyword_search_safe(
            query,
            limit,
            project=project,
            tags=tags,
            projects=projects,
            exclude_projects=exclude_projects,
        )

    def list_recent(self, limit: int = 10) -> list[dict[str, Any]]:
        """List most recent memories."""
        rows = self._reader().execute("SELECT * FROM memories ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in rows]

    def get(self, memory_id: int) -> dict[str, Any] | None:
        """Get a single memory by ID."""
        row = self._reader().execute("SELECT * FROM memories WHERE id=?", (memory_id,)).fetchone()
        return dict(row) if row else None

    def delete(self, memory_id: int) -> bool:
        """Delete from SQLite, FTS5, and ChromaDB (including all chunks).

        Rolls back and re-raises if FTS5 deletion fails.
        """
        db = self._db()
        try:
            db.execute("BEGIN IMMEDIATE")
            # Read original data first (needed for FTS5 content-sync delete)
            row = db.execute("SELECT title, text, tags FROM memories WHERE id=?", (memory_id,)).fetchone()
            if not row:
                db.rollback()
                return False

            # Delete from FTS5 first (requires original values for content-sync)
            self._fts_delete(db, memory_id, row["title"], row["text"], row["tags"])

            # Delete from SQLite (AFTER DELETE trigger enqueues tombstone in pending)
            db.execute("DELETE FROM memories WHERE id=?", (memory_id,))
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

        self.flush_index()
        logger.info(f"Deleted memory #{memory_id} (including chunks)")
        return True

    def get_stats(self) -> dict[str, Any]:
        """Get memory store statistics."""
        db = self._reader()
        total = db.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
        projects = db.execute(
            "SELECT project, COUNT(*) as cnt FROM memories GROUP BY project ORDER BY cnt DESC"
        ).fetchall()
        latest = db.execute("SELECT created_at FROM memories ORDER BY id DESC LIMIT 1").fetchone()

        return {
            "total_memories": total,
            "chroma_count": self._collection.count(),
            "embedding_model": self._provider.model_name,
            "embedding_dim": self._provider.dimension,
            "rerank_model": self._reranker.model_name if self._reranker else "none",
            "projects": {r[0] or "(none)": r[1] for r in projects},
            "latest_memory": latest[0] if latest else None,
            "data_dir": self.data_dir,
        }

    def rebuild_fts(self) -> None:
        """Rebuild FTS5 index with jieba tokenization. Use after first installing jieba."""
        logger.info("Rebuilding FTS5 index with jieba tokenization...")
        with closing(self._db()) as db, db:
            # Purge existing FTS5 index
            db.execute("INSERT INTO memories_fts(memories_fts) VALUES ('delete-all')")

            # Re-index all memories with jieba tokenization
            rows = db.execute("SELECT id, title, text, tags FROM memories ORDER BY id").fetchall()
            for r in rows:
                self._fts_insert(db, r["id"], r["title"], r["text"], r["tags"])

        logger.info(f"FTS5 rebuild complete: {len(rows)} memories re-indexed with jieba")

    def rebuild_vectors(self) -> None:
        """Re-embed all memories in ChromaDB with chunking. Use after changing embedding model."""
        logger.info("Rebuilding vector index (with chunking)...")
        with self._index_lock:
            with closing(self._db()) as db, db:
                # WHERE true disambiguates SQLite UPSERT ON CONFLICT from JOIN ON syntax
                db.execute(
                    "INSERT INTO pending(id, revision) "
                    "SELECT id, 1 FROM memories WHERE true "
                    "ON CONFLICT(id) DO UPDATE SET revision = pending.revision + 1"
                )
            existing = self._collection.get(include=[])["ids"]
            if existing:
                self._collection.delete(ids=existing)
            flushed = self._flush_index_locked()
            self._set_meta("embedding_model", self._provider.model_name)
        logger.info(f"Rebuild complete: {flushed} memories re-embedded with {self._provider.model_name}")

"""Persistent per-turn queue for the single local Hebb daemon."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import sqlite3
import time
from contextlib import closing, suppress
from pathlib import Path
from typing import Any

from hebb.agents.engineering import dialogue_topics, render, select_evidence
from hebb.config.settings import Settings
from hebb.config.tracking import active_projects, current_policy, project_key
from hebb.embedding.base import EmbeddingProvider
from hebb.integrations.engineering import validate_events
from hebb.models.memory import Memory, MemoryMetadata
from hebb.storage.sqlite_store import SQLiteMemoryStore

logger = logging.getLogger(__name__)
_HOSTS = {"hook:stop": "claude", "hook:codex-stop": "codex", "hook:antigravity-stop": "antigravity"}


class EngineeringQueue:
    """One consumer per daemon, with SQLite leases for crash recovery."""

    def __init__(self, settings: Settings, store: SQLiteMemoryStore, embedder: EmbeddingProvider):
        self.path = Path(settings.db_path).with_name("engineering.sqlite3")
        self.settings = settings
        self.store = store
        self.embedder = embedder
        self.wake = asyncio.Event()
        self.task: asyncio.Task[None] | None = None
        if self.path.exists():
            self._start()

    def _start(self) -> None:
        self.wake.set()
        if not self.task or self.task.done():
            self.task = asyncio.create_task(self._run())

    def _sql(self, sql: str, args: tuple = ()) -> tuple | None:
        with closing(sqlite3.connect(self.path, timeout=0.05)) as db, db:
            self._schema(db)
            return db.execute(sql, args).fetchone()

    @staticmethod
    def _schema(db: sqlite3.Connection) -> None:
        db.execute("""CREATE TABLE IF NOT EXISTS jobs (
            id TEXT PRIMARY KEY, project TEXT, payload TEXT, attempts INTEGER DEFAULT 0,
            due REAL DEFAULT 0)""")
        db.execute("CREATE INDEX IF NOT EXISTS jobs_pending ON jobs(due) WHERE payload IS NOT NULL AND attempts<3")

    def _enqueue(self, key: str, project: str, root: Path, payload: str) -> None:
        """Register the verified local path and job together, outside the model payload."""
        with closing(sqlite3.connect(self.path, timeout=0.1)) as db, db:
            self._schema(db)
            db.execute("CREATE TABLE IF NOT EXISTS repositories(project TEXT PRIMARY KEY, root TEXT NOT NULL)")
            db.execute("INSERT OR IGNORE INTO repositories VALUES(?,?)", (project, str(root)))
            db.execute("INSERT OR IGNORE INTO jobs(id,project,payload) VALUES(?,?,?)", (key, project, payload))

    async def submit(self, memory: Memory, observation: Any) -> None:
        """Queue validated evidence without coupling conversation success to the observer."""
        if not isinstance(observation, dict):
            return
        batches = observation.get("batches", [observation])
        if not isinstance(batches, list):
            return
        for batch in batches:
            if isinstance(batch, dict):
                await self._submit_one(memory, batch, include_topics="batches" not in observation)

    async def _submit_one(self, memory: Memory, observation: dict, *, include_topics: bool) -> None:
        try:
            project = observation["project"]
            policy = current_policy(self.settings)
            if not policy or not policy.enabled:
                return
            if "root" in observation:
                root = Path(observation["root"])
                if (
                    not root.is_absolute()
                    or root.resolve() != root
                    or not policy.permits(root)
                    or project_key(root) != project
                ):
                    return
            else:
                # Legacy hooks sent hashes for explicitly configured roots only.
                root = active_projects(self.settings, project)[project]
            sid = memory.metadata.session_id
            turn = memory.metadata.turn
            if not sid or turn is None:
                return
            host = _HOSTS.get(memory.source or "")
            if not host:
                return
            key = hashlib.sha256(json.dumps([project, host, sid, turn]).encode()).hexdigest()
            meta = MemoryMetadata.model_validate(
                {
                    "session_id": sid,
                    "turn": turn,
                    "host": host,
                    "engineering_project": project,
                    "events": validate_events(observation["events"]),
                    "topics": dialogue_topics(memory.content) if include_topics else [],
                    "dialogue_id": memory.id,
                    "observation_id": key,
                }
            )
            await asyncio.to_thread(self._enqueue, key, project, root, meta.model_dump_json())
            self._start()
        except Exception:
            logger.warning("Engineering submission skipped")

    async def process_one(self) -> bool:
        """Claim one due turn and acknowledge only after durable indexed storage."""
        now = time.time()
        # Idle queues must not probe every previously visited checkout.
        due = await asyncio.to_thread(
            self._sql, "SELECT 1 FROM jobs WHERE payload IS NOT NULL AND attempts<3 AND due<=? LIMIT 1", (now,)
        )
        if not due:
            return False
        projects = await asyncio.to_thread(active_projects, self.settings)
        if not projects:
            return False
        row = await asyncio.to_thread(
            self._sql,
            """UPDATE jobs SET due=? WHERE id=(
            SELECT id FROM jobs WHERE project IN (SELECT value FROM json_each(?))
            AND payload IS NOT NULL AND attempts<3 AND due<=?
            ORDER BY rowid LIMIT 1) RETURNING id,payload,attempts,project""",
            (now + 180, json.dumps(list(projects)), now),
        )
        if not row:
            return False
        key, payload, attempts, project = row
        try:
            meta = MemoryMetadata.model_validate_json(payload)
            ids = await select_evidence(self.settings, (meta.model_extra or {})["events"])
            data = render(meta, ids)
            if project not in active_projects(self.settings, project):
                return False
            embedding = await self.embedder.embed(data.content)
            if project not in active_projects(self.settings, project):
                return False
            await self.store.create(data, embedding=embedding)
            await asyncio.to_thread(self._sql, "UPDATE jobs SET payload=NULL WHERE id=?", (key,))
        except asyncio.CancelledError:
            await asyncio.to_thread(self._sql, "UPDATE jobs SET due=0 WHERE id=?", (key,))
            raise
        except Exception:
            logger.warning("Engineering extraction failed (attempt %d/3)", attempts + 1)
            await asyncio.to_thread(
                self._sql, "UPDATE jobs SET attempts=attempts+1,due=? WHERE id=?", (time.time() + 5 * 2**attempts, key)
            )
        return True

    async def _run(self) -> None:
        while True:
            # Give foreground hook requests priority over a burst of queued writes.
            await asyncio.sleep(0.02)
            self.wake.clear()
            try:
                if await self.process_one():
                    continue
            except Exception:
                logger.warning("Engineering queue unavailable")
            with suppress(TimeoutError):
                await asyncio.wait_for(self.wake.wait(), timeout=5)

    async def close(self) -> None:
        """Stop before storage and embedding resources close."""
        if self.task:
            self.task.cancel()
            with suppress(asyncio.CancelledError):
                await self.task

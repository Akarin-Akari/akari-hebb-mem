"""Bounded, model-free SQLite hot backups with verified SHA-256 manifests.

Uses ``sqlite3.Connection.backup`` so live WAL-mode databases can be snapshotted
safely without stopping writers. Only a closed, integrity-checked database is
published alongside its JSON manifest via atomic hard-link creation.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import sqlite3
import tempfile
import time
import uuid
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_TIMEOUT_SECONDS = 30.0
_MAX_MANIFEST_BYTES = 1024 * 1024
_BUSINESS_TABLES = (
    "memories",
    "pending",
    "index_outbox",
    "dream_runs",
    "dream_changes",
    "dream_reads",
    "meta",
)
_BASE_COLUMNS = frozenset({"id", "title", "text", "tags", "project", "source", "created_at", "updated_at"})
_VERIFICATION_FIELDS = (
    "schema_version",
    "memory_count",
    "table_counts",
    "content_sha256",
    "size_bytes",
    "file_sha256",
    "integrity_check",
)


class SnapshotError(RuntimeError):
    """Stable, content-free error suitable for CLI and HTTP translation."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(message)


def _check_deadline(deadline: float) -> None:
    if time.monotonic() >= deadline:
        raise SnapshotError("DEADLINE_EXCEEDED", "Snapshot deadline exceeded.")


def _deadline(value: float | None) -> float:
    if value is None:
        value = time.monotonic() + DEFAULT_TIMEOUT_SECONDS
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise SnapshotError("BACKUP_FAILED", "Snapshot deadline must be a finite monotonic timestamp.")
    _check_deadline(float(value))
    return float(value)


def _readonly(path: Path, deadline: float, *, immutable: bool = False) -> sqlite3.Connection:
    _check_deadline(deadline)
    uri = path.as_uri() + "?mode=ro" + ("&immutable=1" if immutable else "")
    connection = sqlite3.connect(
        uri,
        uri=True,
        isolation_level=None,
        timeout=min(0.025, max(0.0, deadline - time.monotonic())),
    )
    connection.set_progress_handler(lambda: int(time.monotonic() >= deadline), 1000)
    return connection


def _json_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode("utf-8")


def _cell(value: Any) -> list[str]:
    # Type tags distinguish NULL, bytes, text, integers and floating point values.
    if value is None:
        return ["null"]
    if isinstance(value, bytes):
        return ["blob", value.hex()]
    if isinstance(value, float):
        return ["real", value.hex()]
    if isinstance(value, int):
        return ["integer", str(value)]
    return ["text", str(value)]


def _business_summary(connection: sqlite3.Connection, deadline: float) -> dict[str, Any]:
    version = int(connection.execute("PRAGMA user_version").fetchone()[0])
    all_tables = {
        row[0]
        for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        )
    }
    digest = hashlib.sha256(b"akari-snapshot-content-v1\n")
    digest.update(_json_bytes({"schema_version": version}))

    counts: dict[str, int] = {}
    selected_tables = [t for t in _BUSINESS_TABLES if t in all_tables]
    if not selected_tables:
        # Fallback for generic SQLite databases without akari-mem tables
        selected_tables = sorted(all_tables)

    for table in selected_tables:
        _check_deadline(deadline)
        columns = [row[1] for row in connection.execute(f'PRAGMA table_xinfo("{table}")')]
        if table == "memories" and not _BASE_COLUMNS.issubset(columns):
            raise SnapshotError("BACKUP_FAILED", "Snapshot is missing required memory columns.")
        digest.update(_json_bytes({"table": table, "columns": columns}))
        row_hashes: list[bytes] = []
        for row in connection.execute(f'SELECT * FROM "{table}"'):
            _check_deadline(deadline)
            row_hashes.append(hashlib.sha256(_json_bytes([_cell(value) for value in row])).digest())
        row_hashes.sort()
        _check_deadline(deadline)
        counts[table] = len(row_hashes)
        digest.update(len(row_hashes).to_bytes(8, "big"))
        for row_hash in row_hashes:
            digest.update(row_hash)

    return {
        "schema_version": version,
        "memory_count": counts.get("memories", 0),
        "table_counts": counts,
        "content_sha256": digest.hexdigest(),
    }


def _file_signature(path: Path) -> tuple[int, int, int, int]:
    status = path.stat()
    return status.st_dev, status.st_ino, status.st_size, status.st_mtime_ns


def _check_standalone(path: Path) -> None:
    # Immutable readers must not silently omit committed WAL or a hot journal.
    for suffix in ("-wal", "-journal"):
        sidecar = Path(str(path) + suffix)
        if sidecar.exists() and sidecar.stat().st_size:
            raise SnapshotError("BACKUP_FAILED", "Snapshot still has a WAL or rollback journal.")


def _check_destination_sidecars(path: Path) -> None:
    # Even empty files and dangling symlinks reserve this SQLite namespace.
    if any(os.path.lexists(str(path) + suffix) for suffix in ("-wal", "-journal", "-shm")):
        raise SnapshotError("DESTINATION_EXISTS", "Snapshot destination has existing SQLite sidecars.")


def _compute_file_sha256(path: Path, deadline: float) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            _check_deadline(deadline)
            block = handle.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _check_manifest_against_verification(manifest: dict[str, Any], verification: dict[str, Any]) -> None:
    required = (*_VERIFICATION_FIELDS, "created_at", "reason")
    if not all(key in manifest for key in required):
        raise SnapshotError("BACKUP_FAILED", "Snapshot manifest is incomplete.")
    if "sha256" in manifest and not hmac.compare_digest(
        str(manifest["sha256"]), str(verification["file_sha256"])
    ):
        raise SnapshotError("BACKUP_FAILED", "Snapshot sha256 does not match its manifest.")
    if any(_json_bytes(manifest[key]) != _json_bytes(verification[key]) for key in _VERIFICATION_FIELDS):
        raise SnapshotError("BACKUP_FAILED", "Snapshot does not match its manifest.")


def _check_adjacent_manifest(path: Path, verification: dict[str, Any], deadline: float) -> None:
    manifest_path = Path(str(path) + ".json")
    if not os.path.lexists(manifest_path):
        return
    _check_deadline(deadline)
    with manifest_path.open("rb") as handle:
        encoded = handle.read(_MAX_MANIFEST_BYTES + 1)
    if len(encoded) > _MAX_MANIFEST_BYTES:
        raise SnapshotError("BACKUP_FAILED", "Snapshot manifest is too large.")
    manifest = json.loads(encoded)
    if not isinstance(manifest, dict):
        raise SnapshotError("BACKUP_FAILED", "Snapshot manifest must be a JSON object.")
    _check_manifest_against_verification(manifest, verification)
    _check_deadline(deadline)


def verify_snapshot(snapshot_path: str | Path, *, deadline: float | None = None) -> dict[str, Any]:
    """Read and verify a standalone snapshot, checking its adjacent manifest if present.

    Args:
        snapshot_path: Path to the SQLite snapshot file.
        deadline: Optional monotonic timestamp ceiling.

    Returns:
        Dictionary with verification fields (``sha256``, ``file_sha256``,
        ``content_sha256``, ``size_bytes``, ``integrity_check``, ``memory_count``,
        ``table_counts``, ``schema_version``, ``path``).

    Raises:
        SnapshotError: If verification fails or deadline expires.
    """
    dl = _deadline(deadline)
    try:
        path = Path(snapshot_path).resolve(strict=True)
        if not path.is_file():
            raise SnapshotError("BACKUP_FAILED", "Snapshot must be an existing file.")
        _check_standalone(path)
        before = _file_signature(path)
        with closing(_readonly(path, dl, immutable=True)) as connection:
            integrity = connection.execute("PRAGMA integrity_check").fetchall()
            if integrity != [("ok",)]:
                raise SnapshotError("BACKUP_FAILED", "Snapshot failed SQLite integrity validation.")
            result = _business_summary(connection, dl)
        file_sha = _compute_file_sha256(path, dl)
        _check_standalone(path)
        if _file_signature(path) != before:
            raise SnapshotError("BACKUP_FAILED", "Snapshot changed during verification.")
        result.update(
            path=str(path),
            snapshot_path=str(path),
            size_bytes=before[2],
            sha256=file_sha,
            file_sha256=file_sha,
            integrity_check="ok",
        )
        _check_adjacent_manifest(path, result, dl)
        _check_deadline(dl)
        return result
    except SnapshotError:
        raise
    except (OSError, sqlite3.Error, ValueError, TypeError) as error:
        _check_deadline(dl)
        raise SnapshotError("BACKUP_FAILED", "Snapshot verification failed.") from error


def _partial(destination: Path, owned: list[tuple[Path, int, int]]) -> tuple[int, Path]:
    fd, name = tempfile.mkstemp(prefix=f".{destination.name}.", suffix=".partial", dir=destination.parent)
    status = os.fstat(fd)
    path = Path(name)
    owned.append((path, status.st_dev, status.st_ino))
    return fd, path


def _clean_partials(owned: list[tuple[Path, int, int]]) -> None:
    for path, device, inode in owned:
        try:
            status = path.lstat()
            if (status.st_dev, status.st_ino) == (device, inode):
                path.unlink()
        except OSError:
            pass


def create_snapshot(
    db_path: str | Path,
    destination: str | Path,
    *,
    reason: str = "manual",
    run_id: str | None = None,
    deadline: float | None = None,
) -> dict[str, Any]:
    """Copy committed SQLite state via ``sqlite3.Connection.backup`` and publish a manifest.

    Args:
        db_path: Source SQLite database file path.
        destination: Target snapshot file path (must not already exist).
        reason: Non-empty audit label for the snapshot.
        run_id: Optional caller correlation identifier.
        deadline: Optional monotonic timestamp ceiling.

    Returns:
        Published manifest dictionary containing ``snapshot_path``, ``manifest_path``,
        ``sha256``, ``integrity_check``, ``memory_count``, and related metadata.

    Raises:
        SnapshotError: If backup, verification, or atomic publication fails.
    """
    dl = _deadline(deadline)
    owned: list[tuple[Path, int, int]] = []
    published_target: tuple[Path, int, int] | None = None
    manifest_published = False
    try:
        if not isinstance(reason, str) or not reason.strip() or (run_id is not None and not isinstance(run_id, str)):
            raise SnapshotError("BACKUP_FAILED", "A nonempty reason and optional string run_id are required.")
        source = Path(db_path).resolve(strict=True)
        if not source.is_file():
            raise SnapshotError("BACKUP_FAILED", "Snapshot source must be an existing database file.")
        requested = Path(destination).absolute()
        if os.path.lexists(requested) or os.path.lexists(str(requested) + ".json"):
            raise SnapshotError("DESTINATION_EXISTS", "Snapshot destination or manifest already exists.")
        _check_destination_sidecars(requested)
        target = requested.resolve()
        manifest_path = Path(str(target) + ".json")
        if target == source:
            raise SnapshotError("BACKUP_FAILED", "Snapshot source and destination must differ.")
        if not target.parent.is_dir():
            raise SnapshotError("BACKUP_FAILED", "Snapshot destination directory does not exist.")
        _check_deadline(dl)

        fd, temporary = _partial(target, owned)
        target_dev, target_ino = owned[-1][1], owned[-1][2]
        os.close(fd)
        with closing(_readonly(source, dl)) as reader, closing(
            sqlite3.connect(temporary, isolation_level=None, timeout=0.025)
        ) as writer:
            writer.set_progress_handler(lambda: int(time.monotonic() >= dl), 1000)
            reader.backup(
                writer,
                pages=64,
                sleep=0.005,
                progress=lambda _status, _remaining, _total: _check_deadline(dl),
            )
            _check_deadline(dl)
            if writer.execute("PRAGMA journal_mode=DELETE").fetchone()[0] != "delete":
                raise SnapshotError("BACKUP_FAILED", "Could not finish a standalone snapshot.")

        _check_deadline(dl)
        with temporary.open("r+b") as handle:
            os.fsync(handle.fileno())

        verification = verify_snapshot(temporary, deadline=dl)
        result: dict[str, Any] = {
            **verification,
            "path": str(target),
            "snapshot_path": str(target),
            "manifest_path": str(manifest_path),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "reason": reason,
            "run_id": run_id,
        }
        fd, manifest_temporary = _partial(manifest_path, owned)
        with os.fdopen(fd, "wb") as handle:
            handle.write(_json_bytes(result) + b"\n")
            handle.flush()
            os.fsync(handle.fileno())

        _check_destination_sidecars(target)
        _check_deadline(dl)
        os.link(temporary, target)
        published_target = (target, target_dev, target_ino)
        _check_destination_sidecars(target)
        _check_deadline(dl)
        os.link(manifest_temporary, manifest_path)
        manifest_published = True
        return result
    except SnapshotError:
        raise
    except FileExistsError as error:
        raise SnapshotError("DESTINATION_EXISTS", "Snapshot destination or manifest already exists.") from error
    except (OSError, sqlite3.Error, ValueError, TypeError) as error:
        _check_deadline(dl)
        raise SnapshotError("BACKUP_FAILED", "Snapshot creation or manifest publication failed.") from error
    finally:
        if published_target is not None and not manifest_published:
            _clean_partials([published_target])
        _clean_partials(owned)


def create_backup(
    db_path: str | Path,
    backup_dir: str | Path,
    *,
    reason: str = "manual",
    run_id: str | None = None,
    deadline: float | None = None,
) -> dict[str, Any]:
    """Create a verified hot SQLite backup and manifest inside ``backup_dir``.

    Args:
        db_path: Path to the source SQLite database.
        backup_dir: Directory where the snapshot ``.db`` and ``.db.json`` manifest
            will be created (created automatically if missing).
        reason: Optional audit reason recorded in the manifest.
        run_id: Optional correlation identifier recorded in the manifest.
        deadline: Optional monotonic timestamp ceiling.

    Returns:
        Manifest dictionary including ``snapshot_path``, ``manifest_path``,
        ``sha256``, ``integrity_check``, ``memory_count``, and metadata.
    """
    source = Path(db_path)
    out_dir = Path(backup_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    destination = out_dir / f"{source.stem}-{stamp}-{uuid.uuid4().hex[:8]}.db"
    return create_snapshot(source, destination, reason=reason, run_id=run_id, deadline=deadline)


def verify_backup(manifest_path: str | Path, *, deadline: float | None = None) -> bool:
    """Verify a backup manifest and its referenced SQLite snapshot.

    Checks that the manifest JSON is valid and complete, the snapshot file exists,
    its SHA-256 digest matches the manifest, SQLite ``PRAGMA integrity_check``
    passes, and logical business-table checksums match.

    Args:
        manifest_path: Path to the backup manifest JSON file.
        deadline: Optional monotonic timestamp ceiling.

    Returns:
        ``True`` if every integrity and checksum check passes; ``False`` on any
        missing file, corruption, or tampering.
    """
    try:
        dl = _deadline(deadline)
        mpath = Path(manifest_path)
        if not mpath.is_file():
            return False
        with mpath.open("rb") as handle:
            encoded = handle.read(_MAX_MANIFEST_BYTES + 1)
        if len(encoded) > _MAX_MANIFEST_BYTES:
            return False
        manifest = json.loads(encoded)
        if not isinstance(manifest, dict):
            return False

        snap_raw = manifest.get("snapshot_path") or manifest.get("path")
        expected_sha = manifest.get("sha256") or manifest.get("file_sha256")
        if not isinstance(snap_raw, str) or not snap_raw or not isinstance(expected_sha, str) or not expected_sha:
            return False

        snap_path = Path(snap_raw)
        if not snap_path.is_file():
            return False

        verification = verify_snapshot(snap_path, deadline=dl)
        if not hmac.compare_digest(expected_sha, str(verification["sha256"])):
            return False
        _check_manifest_against_verification(manifest, verification)
        return True
    except Exception:
        return False

"""Unified direct-sidecar federated retrieval for Hebb Mind + akari_mem."""

from __future__ import annotations

import logging
import math
import os
import re
import sqlite3
import threading
import time
from collections.abc import Callable, Sequence
from contextlib import closing
from pathlib import Path
from typing import Any, TypeGuard

import httpx

from akari_mem.env_loader import resolve_config as resolve_akari_config
from akari_mem.tokenizer import tokenize_for_fts
from hebb.config.settings import Settings
from hebb.config.tracking import git_root, project_key

logger = logging.getLogger(__name__)

_WORD_CHAR_RE = re.compile(r"\w", re.UNICODE)
_MAX_DENYLIST_DIR_SCAN = 512
_HTTP_TIMEOUT_CAP_SECONDS = 8.0
_DEFAULT_SQLITE_BASE_SCORE = 0.35
_SQLITE_MIN_SCORE = 0.20
_SQLITE_RANK_STEP = 0.01
# Theoretical maximum for 2-list RRF with k=60 (MemoryStore._rrf_fusion): 1/61 + 1/61.
_RRF_MAX_SCORE = 2.0 / 61.0


def _readonly_sqlite_uri(path: Path) -> str:
    """Return a percent-encoded SQLite read-only ``file:`` URI for ``path``."""
    return f"{path.resolve().as_uri()}?mode=ro"


def _is_finite_number(val: Any) -> TypeGuard[int | float]:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _sigmoid(logit: float) -> float:
    """Map an unbounded cross-encoder logit monotonically onto ``[0.0, 1.0]``."""
    if logit >= 0.0:
        return 1.0 / (1.0 + math.exp(-logit))
    exp_x = math.exp(logit)
    return exp_x / (1.0 + exp_x)


def _normalize_akari_score(
    row: dict[str, Any],
    *,
    default_score: float,
    is_logit: bool = False,
) -> float:
    """Normalize raw ``akari_mem`` scores onto Hebb's ``[0.0, 1.0]`` scale.

    - ``rerank_score``: ``akari_mem`` ``LocalReranker`` (``CrossEncoder.predict``),
      ``APIReranker``, and normalized ``OnnxReranker`` emit post-sigmoid
      probabilities directly in ``[0.0, 1.0]``; those are kept as-is without a
      second sigmoid. Legacy raw cross-encoder logits (flagged via ``is_logit``,
      ``rerank_score_scale="logit"``, or values outside ``[0.0, 1.0]``) are
      mapped monotonically via logistic sigmoid.
    - ``rrf_score``: 2-list k=60 RRF sum in ``(0, 2/61]`` scaled by ``_RRF_MAX_SCORE``
      and clamped to ``[0.0, 1.0]``.
    - ``score`` / ``vec_score``: clamped directly into ``[0.0, 1.0]``.
    """
    logit_scale = is_logit or str(row.get("rerank_score_scale") or "").strip().lower() == "logit"
    for key in ("rerank_score", "score", "rrf_score", "vec_score"):
        val = row.get(key)
        if not _is_finite_number(val):
            continue
        numeric = float(val)
        if key == "rerank_score":
            if logit_scale or numeric < 0.0 or numeric > 1.0:
                return _sigmoid(numeric)
            return _clamp01(numeric)
        if key == "rrf_score":
            return _clamp01(numeric / _RRF_MAX_SCORE)
        return _clamp01(numeric)
    if _is_finite_number(default_score):
        return _clamp01(float(default_score))
    return _DEFAULT_SQLITE_BASE_SCORE


def _batch_has_raw_rerank_logits(rows: Sequence[dict[str, Any]]) -> bool:
    """Return True if any row in a sidecar batch carries a raw unbounded rerank logit."""
    for row in rows:
        if not isinstance(row, dict):
            continue
        if str(row.get("rerank_score_scale") or "").strip().lower() == "logit":
            return True
        val = row.get("rerank_score")
        if _is_finite_number(val) and (float(val) < 0.0 or float(val) > 1.0):
            return True
    return False


def _is_path_denied(path: Path, denied_paths: tuple[Path, ...]) -> bool:
    """Return True if ``path`` equals or resides within any denied path."""
    for denied in denied_paths:
        if path.is_relative_to(denied):
            return True
        # macOS can resolve alternate spellings of the same directory.
        if len(path.parts) >= len(denied.parts):
            ancestor = Path(*path.parts[: len(denied.parts)])
            try:
                if denied.exists() and ancestor.exists() and ancestor.samefile(denied):
                    return True
            except OSError:
                continue
    return False


def _worktree_gitdir(root: Path) -> Path | None:
    """Resolve the gitdir target of a linked Git worktree, if ``root/.git`` is a file."""
    marker = root / ".git"
    if not marker.is_file():
        return None
    try:
        with marker.open("rb") as stream:
            line = stream.readline(4097)
        if len(line) > 4096 or not line.startswith(b"gitdir: "):
            return None
        return (root / line[8:].decode("utf-8").strip()).resolve()
    except (OSError, UnicodeDecodeError):
        return None


def _is_repo_denied(root: Path, denied_paths: tuple[Path, ...]) -> bool:
    """Return True if a repository root or its linked worktree gitdir is denied."""
    if _is_path_denied(root, denied_paths):
        return True
    gitdir = _worktree_gitdir(root)
    return gitdir is not None and _is_path_denied(gitdir, denied_paths)


def _add_unique(target: list[str], seen: set[str], value: str) -> None:
    cleaned = value.strip()
    if cleaned and cleaned not in seen:
        seen.add(cleaned)
        target.append(cleaned)


def _add_repo_identifiers(target: list[str], seen: set[str], repo_root: Path) -> None:
    if repo_root.name:
        _add_unique(target, seen, repo_root.name)
    _add_unique(target, seen, project_key(repo_root))


def _scan_denied_child_repos(denied_dir: Path) -> list[Path]:
    """Return immediate child Git repository roots under a denied parent directory."""
    if not denied_dir.is_dir() or (denied_dir / ".git").exists():
        return []
    repos: list[Path] = []
    try:
        with os.scandir(denied_dir) as entries:
            for idx, entry in enumerate(entries):
                if idx >= _MAX_DENYLIST_DIR_SCAN:
                    break
                try:
                    if not entry.is_dir(follow_symlinks=True):
                        continue
                    child = Path(entry.path).resolve()
                    if (child / ".git").exists():
                        repos.append(child)
                except OSError:
                    continue
    except OSError:
        return []
    return repos


def _known_denied_engineering_repos(settings: Settings, denied_paths: tuple[Path, ...]) -> list[Path]:
    """Read known repository roots from engineering.sqlite3 and return those matching the denylist."""
    eng_db = Path(settings.db_path).with_name("engineering.sqlite3")
    if not eng_db.is_file():
        return []
    matched: list[Path] = []
    try:
        uri = _readonly_sqlite_uri(eng_db)
        with closing(sqlite3.connect(uri, uri=True, timeout=0.05)) as conn:
            if not conn.execute("SELECT 1 FROM sqlite_master WHERE name='repositories'").fetchone():
                return []
            for (raw_root,) in conn.execute("SELECT root FROM repositories"):
                if not isinstance(raw_root, str) or not raw_root:
                    continue
                root = Path(raw_root).resolve()
                if _is_repo_denied(root, denied_paths):
                    matched.append(root)
    except (OSError, sqlite3.Error, ValueError):
        return []
    return matched


def excluded_knowledge_projects(
    settings: Settings,
    cwd: str | Path | None = None,
) -> tuple[str, ...]:
    """Compute knowledge-base project labels to exclude from federated recall.

    Merges explicit ``settings.excluded_knowledge_projects`` with repository names
    and canonical ``project_key`` hashes matching ``settings.engineering_denylist``.
    Empty project labels and ordinary personal non-repository project labels are
    never excluded automatically.

    Args:
        settings: Active Hebb Mind configuration.
        cwd: Optional working directory to resolve a nested denied repository or
            linked Git worktree against ``settings.engineering_denylist``.

    Returns:
        Deduplicated tuple of project names/keys to exclude.
    """
    excluded: list[str] = []
    seen: set[str] = set()

    for project in settings.excluded_knowledge_projects:
        _add_unique(excluded, seen, project)

    denied_paths = tuple(
        Path(raw).expanduser().resolve() for raw in settings.engineering_denylist if raw and raw.strip()
    )
    if not denied_paths:
        return tuple(excluded)

    for denied in denied_paths:
        _add_repo_identifiers(excluded, seen, denied)
        for child_repo in _scan_denied_child_repos(denied):
            _add_repo_identifiers(excluded, seen, child_repo)

    for repo_root in _known_denied_engineering_repos(settings, denied_paths):
        _add_repo_identifiers(excluded, seen, repo_root)

    if cwd is not None:
        try:
            cwd_path = Path(cwd).expanduser().resolve()
            cwd_repo_root = git_root(cwd_path)
            if cwd_repo_root is not None and _is_repo_denied(cwd_repo_root, denied_paths):
                _add_repo_identifiers(excluded, seen, cwd_repo_root)
        except (OSError, RuntimeError):
            pass

    return tuple(excluded)


def _parse_tags(raw_tags: Any) -> list[str]:
    if isinstance(raw_tags, list):
        return [str(t).strip() for t in raw_tags if str(t).strip()]
    if isinstance(raw_tags, str):
        return [t.strip() for t in raw_tags.split(",") if t.strip()]
    return []


def normalize_akari_record(
    row: dict[str, Any],
    *,
    default_score: float = _DEFAULT_SQLITE_BASE_SCORE,
    is_logit: bool = False,
) -> dict[str, Any]:
    """Normalize a raw ``akari_mem`` search hit into a Hebb federated candidate dict.

    Preserves post-sigmoid ``[0.0, 1.0]`` ``rerank_score`` probabilities directly
    (avoiding double-sigmoid compression), maps legacy raw logits via logistic
    sigmoid, scales 2-list k=60 ``rrf_score`` values, and clamps ``score``/``vec_score``
    onto Hebb's ``[0.0, 1.0]`` scale.

    Args:
        row: Raw record dictionary from ``GET /deep`` or read-only SQLite fallback.
        default_score: Score assigned when ``row`` carries no valid numeric score field.
        is_logit: Set True when the enclosing response batch is known to emit raw
            unbounded logits rather than ``[0.0, 1.0]`` probabilities.

    Returns:
        Candidate dict with bounded ``[0.0, 1.0]`` ``score`` and ``relevance_score``,
        ``source``, and ``memory``.
    """
    title = str(row.get("title") or "").strip()
    body = str(row.get("text") or row.get("content") or "").strip()
    if title and body and not body.startswith(title):
        content = f"{title}\n{body}"
    else:
        content = body or title

    project = str(row.get("project") or "").strip()
    tags = _parse_tags(row.get("tags"))
    score = _normalize_akari_score(row, default_score=default_score, is_logit=is_logit)

    row_id = row.get("id", "")
    return {
        "score": score,
        "relevance_score": score,
        "source": "akari_mem",
        "memory": {
            "id": f"akari:{row_id}",
            "partition_id": "akari_mem",
            "content": content,
            "tags": tags,
            "project": project,
        },
    }


def _resolve_akari_db_path(settings: Settings) -> Path:
    if settings.akari_mem_db_path:
        return Path(settings.akari_mem_db_path).expanduser()
    cfg = resolve_akari_config()
    return Path(str(cfg["data_dir"])) / "akari-mem.db"


def _search_sidecar_http(
    query: str,
    *,
    base_url: str,
    limit: int,
    exclude_projects: tuple[str, ...],
    timeout: float,
) -> list[dict[str, Any]] | None:
    """Query ``GET {base_url}/deep`` directly without proxies or daemon auto-spawn."""
    if timeout <= 0:
        return None
    params: dict[str, str | int] = {"q": query, "limit": limit}
    if exclude_projects:
        params["exclude_projects"] = ",".join(exclude_projects)

    url = f"{base_url.rstrip('/')}/deep"
    http_timeout = min(timeout, _HTTP_TIMEOUT_CAP_SECONDS)
    try:
        with httpx.Client(trust_env=False) as client:
            response = client.get(url, params=params, timeout=http_timeout)
        if response.status_code != 200:
            return None
        payload = response.json()
        if not isinstance(payload, list):
            return None
        return [item for item in payload if isinstance(item, dict)]
    except Exception:
        logger.debug("akari_mem HTTP /deep failed; falling back to local SQLite FTS5", exc_info=True)
        return None


def _fts_terms(query: str) -> list[str]:
    """Tokenize ``query`` via ``akari_mem.tokenizer.tokenize_for_fts`` into safe FTS5 terms."""
    tokenized = tokenize_for_fts(query)
    seen: set[str] = set()
    terms: list[str] = []
    for raw_tok in tokenized.split():
        cleaned = raw_tok.replace('"', "").strip()
        if not cleaned or not _WORD_CHAR_RE.search(cleaned):
            continue
        key = cleaned.lower()
        if key in seen:
            continue
        seen.add(key)
        terms.append(cleaned)
    return terms


def _search_sidecar_sqlite(
    query: str,
    *,
    db_path: Path,
    limit: int,
    exclude_projects: tuple[str, ...],
) -> list[dict[str, Any]]:
    """Run read-only local SQLite FTS5 search using ``tokenize_for_fts``."""
    if not db_path.is_file():
        return []
    terms = _fts_terms(query)
    if not terms:
        return []

    excluded_lower = tuple(dict.fromkeys(p.strip().lower() for p in exclude_projects if p.strip()))
    exclude_sql = ""
    exclude_params: list[str] = []
    if excluded_lower:
        placeholders = ",".join("?" for _ in excluded_lower)
        exclude_sql = f" AND LOWER(TRIM(COALESCE(m.project, ''))) NOT IN ({placeholders})"
        exclude_params = list(excluded_lower)

    sql = (
        "SELECT m.id, m.title, m.text, m.tags, m.project "
        "FROM memories m "
        "JOIN memories_fts f ON m.id = f.rowid "
        f"WHERE memories_fts MATCH ?{exclude_sql} "
        "ORDER BY rank LIMIT ?"
    )

    try:
        uri = _readonly_sqlite_uri(db_path)
        with closing(sqlite3.connect(uri, uri=True, timeout=1.0)) as conn:
            conn.row_factory = sqlite3.Row
            and_query = " ".join(f'"{t}"' for t in terms)
            rows: list[sqlite3.Row] = []
            try:
                rows = conn.execute(sql, (and_query, *exclude_params, limit)).fetchall()
            except sqlite3.Error:
                rows = []
            if not rows and len(terms) > 1:
                or_query = " OR ".join(f'"{t}"' for t in terms)
                rows = conn.execute(sql, (or_query, *exclude_params, limit)).fetchall()
            return [dict(r) for r in rows]
    except (OSError, sqlite3.Error):
        logger.debug("Read-only SQLite FTS5 fallback failed for %s", db_path, exc_info=True)
        return []


def search_knowledge_sidecar(
    query: str,
    *,
    settings: Settings,
    limit: int = 5,
    exclude_projects: Sequence[str] = (),
    timeout: float = 8.0,
) -> list[dict[str, Any]]:
    """Search the ``akari_mem`` knowledge sidecar directly with read-only SQLite fallback.

    Primary path issues ``GET {akari_mem_url}/deep`` with ``trust_env=False`` and a
    capped timeout (``min(timeout, 8.0)``) without ever spawning a daemon. Any HTTP,
    timeout, non-200, or JSON error immediately falls back to local read-only SQLite
    FTS5 search tokenized with :func:`akari_mem.tokenizer.tokenize_for_fts`.

    Args:
        query: Search query string.
        settings: Active Hebb Mind settings providing ``akari_mem_url`` and optional
            ``akari_mem_db_path``.
        limit: Maximum number of normalized candidates to return.
        exclude_projects: Project labels/keys to exclude (case-insensitive exact match).
        timeout: Caller timeout budget in seconds (HTTP requests are capped at 8.0s).

    Returns:
        List of normalized Hebb candidate dictionaries.
    """
    if not query.strip() or limit <= 0:
        return []

    cleaned_exclusions = tuple(dict.fromkeys(p.strip() for p in exclude_projects if p and p.strip()))
    excluded_lower = {p.lower() for p in cleaned_exclusions}

    raw_rows = _search_sidecar_http(
        query,
        base_url=settings.akari_mem_url,
        limit=limit,
        exclude_projects=cleaned_exclusions,
        timeout=timeout,
    )
    if raw_rows is None:
        raw_rows = _search_sidecar_sqlite(
            query,
            db_path=_resolve_akari_db_path(settings),
            limit=limit,
            exclude_projects=cleaned_exclusions,
        )

    batch_is_logit = _batch_has_raw_rerank_logits(raw_rows)
    candidates: list[dict[str, Any]] = []
    for idx, row in enumerate(raw_rows):
        project = str(row.get("project") or "").strip()
        if project and project.lower() in excluded_lower:
            continue
        fallback_score = round(max(_SQLITE_MIN_SCORE, _DEFAULT_SQLITE_BASE_SCORE - _SQLITE_RANK_STEP * idx), 4)
        candidates.append(normalize_akari_record(row, default_score=fallback_score, is_logit=batch_is_logit))
        if len(candidates) >= limit:
            break
    return candidates


def federated_recall(
    query: str,
    *,
    hebb_fetcher: Callable[[], list[dict[str, Any]]],
    settings: Settings,
    cwd: str | Path | None = None,
    limit: int = 5,
    timeout: float | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run Hebb recall and knowledge-sidecar search concurrently under one deadline.

    Runs each source in a daemon :class:`threading.Thread` (rather than
    :class:`~concurrent.futures.ThreadPoolExecutor`, whose ``atexit`` handler
    blocks process exit until every worker finishes) so a timed-out branch
    neither stalls the caller nor delays CLI hook exit. Failure or timeout on
    either side preserves the other side's results intact.

    Args:
        query: Search query string.
        hebb_fetcher: Zero-argument callable returning Hebb candidate dicts.
        settings: Active Hebb Mind settings.
        cwd: Optional working directory for denylist repository resolution.
        limit: Maximum number of knowledge-sidecar hits to request.
        timeout: Optional shared deadline in seconds; defaults to
            ``settings.federated_timeout_seconds``.

    Returns:
        Tuple ``(hebb_hits, kb_hits)``.
    """
    budget = settings.federated_timeout_seconds if timeout is None else timeout
    if budget <= 0:
        return [], []

    run_kb = limit > 0 and bool(query.strip())
    exclude = excluded_knowledge_projects(settings, cwd=cwd) if run_kb else ()

    hebb_done = threading.Event()
    kb_done = threading.Event()
    hebb_box: list[list[dict[str, Any]]] = []
    kb_box: list[list[dict[str, Any]]] = []

    def _run_hebb() -> None:
        try:
            result = hebb_fetcher()
            if isinstance(result, list):
                hebb_box.append(list(result))
        except Exception:
            logger.debug("Federated recall hebb branch failed", exc_info=True)
        finally:
            hebb_done.set()

    def _run_kb() -> None:
        try:
            result = search_knowledge_sidecar(
                query,
                settings=settings,
                limit=limit,
                exclude_projects=exclude,
                timeout=budget,
            )
            if isinstance(result, list):
                kb_box.append(list(result))
        except Exception:
            logger.debug("Federated recall akari_mem branch failed", exc_info=True)
        finally:
            kb_done.set()

    deadline = time.monotonic() + budget
    hebb_thread = threading.Thread(target=_run_hebb, name="hebb-federated-hebb", daemon=True)
    hebb_thread.start()

    kb_thread: threading.Thread | None = None
    if run_kb:
        kb_thread = threading.Thread(target=_run_kb, name="hebb-federated-kb", daemon=True)
        kb_thread.start()

    remaining = deadline - time.monotonic()
    if remaining > 0:
        hebb_done.wait(timeout=remaining)
    if kb_thread is not None:
        remaining = deadline - time.monotonic()
        if remaining > 0:
            kb_done.wait(timeout=remaining)

    hebb_hits = hebb_box[0] if hebb_done.is_set() and hebb_box else []
    kb_hits = kb_box[0] if kb_done.is_set() and kb_box else []
    return hebb_hits, kb_hits


def _item_score(item: Any) -> float:
    if not isinstance(item, dict):
        return 0.0
    raw = item.get("score", 0.0)
    if _is_finite_number(raw):
        return float(raw)
    return 0.0


def _content_fingerprint(item: Any) -> str:
    if not isinstance(item, dict):
        return ""
    mem = item.get("memory")
    if not isinstance(mem, dict):
        return ""
    content = str(mem.get("content") or "")
    return re.sub(r"\s+", "", content)[:80].lower()


def _dedup_pool(pool: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    valid = [item for item in pool if isinstance(item, dict)]
    ordered = sorted(valid, key=_item_score, reverse=True)
    unique: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in ordered:
        fp = _content_fingerprint(item)
        if fp:
            if fp in seen:
                continue
            seen.add(fp)
        unique.append(item)
    return unique


def merge_federated_candidates(
    hebb_pool: Sequence[dict[str, Any]],
    kb_pool: Sequence[dict[str, Any]],
    *,
    max_total: int = 4,
    per_source_quota: int = 2,
) -> list[dict[str, Any]]:
    """Merge Hebb and knowledge-sidecar candidates with quota fairness and deduplication.

    Deduplicates across both pools by normalized first-80-character content fingerprint
    (whitespace stripped and lowercased), keeping the higher-scored copy. Enforces
    ``per_source_quota`` to prevent single-source monopoly, backfills remaining slots up
    to ``max_total`` when one side has fewer unique candidates, and orders final results
    by score descending.

    Args:
        hebb_pool: Candidate list from Hebb recall.
        kb_pool: Candidate list from ``akari_mem`` sidecar recall.
        max_total: Maximum total candidates returned.
        per_source_quota: Guaranteed slots reserved per source before backfill.

    Returns:
        Deduplicated, quota-balanced candidates ordered by score descending.
    """
    if max_total <= 0:
        return []

    hebb_unique = _dedup_pool(hebb_pool)
    kb_unique = _dedup_pool(kb_pool)

    # Resolve cross-source duplicates in favor of the higher-scored candidate.
    hebb_by_fp = {fp: _item_score(item) for item in hebb_unique if (fp := _content_fingerprint(item))}
    kb_by_fp = {fp: _item_score(item) for item in kb_unique if (fp := _content_fingerprint(item))}

    hebb_filtered = [
        item
        for item in hebb_unique
        if not ((fp := _content_fingerprint(item)) and fp in kb_by_fp and kb_by_fp[fp] > hebb_by_fp[fp])
    ]
    kb_filtered = [
        item
        for item in kb_unique
        if not ((fp := _content_fingerprint(item)) and fp in hebb_by_fp and hebb_by_fp[fp] >= kb_by_fp[fp])
    ]

    selected: list[dict[str, Any]] = []
    h_idx = 0
    k_idx = 0
    for _ in range(max(per_source_quota, 0)):
        if len(selected) >= max_total:
            break
        round_items: list[tuple[float, dict[str, Any]]] = []
        if h_idx < len(hebb_filtered):
            round_items.append((_item_score(hebb_filtered[h_idx]), hebb_filtered[h_idx]))
            h_idx += 1
        if k_idx < len(kb_filtered):
            round_items.append((_item_score(kb_filtered[k_idx]), kb_filtered[k_idx]))
            k_idx += 1
        if not round_items:
            break
        round_items.sort(key=lambda pair: pair[0], reverse=True)
        for _, item in round_items:
            if len(selected) >= max_total:
                break
            selected.append(item)

    if len(selected) < max_total:
        leftovers = [*hebb_filtered[h_idx:], *kb_filtered[k_idx:]]
        leftovers.sort(key=_item_score, reverse=True)
        selected.extend(leftovers[: max_total - len(selected)])

    selected.sort(key=_item_score, reverse=True)
    return selected[:max_total]

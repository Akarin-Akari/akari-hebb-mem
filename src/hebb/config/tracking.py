"""Repository policy shared by capture, queue, consolidation and automatic recall."""

from __future__ import annotations

import hashlib
import sqlite3
from contextlib import closing
from pathlib import Path

from hebb.config.settings import Settings


def project_key(root: Path) -> str:
    """Hash the physical Git root, never its basename."""
    return hashlib.sha256(str(root.resolve()).encode()).hexdigest()


def git_root(path: Path) -> Path | None:
    """Resolve nested repositories and Git worktrees to their closest root."""
    path = path.resolve()
    return next((p for p in (path, *path.parents) if (p / ".git").exists()), None)


class RepositoryPolicy:
    """Resolve one operation at a time without scanning workspace directories."""

    def __init__(self, settings: Settings):
        names = settings.engineering_allowlist
        if names is None:
            names = [settings.engineering_project] if settings.engineering_project else []
        self.roots = {Path(p).expanduser().resolve() for p in names if Path(p).expanduser().is_absolute()}
        self.denied = tuple(Path(p).expanduser().resolve() for p in settings.engineering_denylist)
        self.discover = settings.engineering_mode == "denylist"
        self.enabled = (
            settings.storage_type == "sqlite"
            and settings.embedding_provider == "local"
            and settings.engineering_mode != "disabled"
            and (self.discover or bool(self.roots))
        )

    def _excluded(self, path: Path) -> bool:
        for denied in self.denied:
            if path.is_relative_to(denied):
                return True
            # macOS can resolve alternate spellings of the same directory.
            if len(path.parts) >= len(denied.parts):
                ancestor = Path(*path.parts[: len(denied.parts)])
                if denied.exists() and ancestor.exists() and ancestor.samefile(denied):
                    return True
        return False

    def permits(self, root: Path) -> bool:
        """Check a canonical repository root, with recursive exclusions first."""
        if not self.enabled or self._excluded(root) or not (self.discover or root in self.roots):
            return False
        marker = root / ".git"
        if marker.is_dir():
            return True
        if not marker.is_file():
            return False
        # A linked worktree outside an excluded checkout still points into its .git directory.
        with marker.open("rb") as stream:
            line = stream.readline(4097)
        if len(line) > 4096 or not line.startswith(b"gitdir: "):
            return False
        directory = (root / line[8:].decode().strip()).resolve()
        return directory.is_dir() and not self._excluded(directory)

    def resolve(self, path: Path) -> Path | None:
        """Attribute an operation only to its closest eligible repository."""
        path = path.resolve()
        if self._excluded(path):
            return None
        root = git_root(path)
        return root if root and self.permits(root) else None


def current_policy(settings: Settings) -> RepositoryPolicy | None:
    """Refresh policy without changing daemon storage or model endpoints."""
    from hebb.config.loader import find_config_file, load_settings

    try:
        if settings.home_dir:
            path = find_config_file()
            if not path:
                return None
            current = load_settings(path)
            if current.db_path != settings.db_path or settings.embedding_provider != "local":
                return None
            settings = current
        return RepositoryPolicy(settings)
    except (ValueError, OSError, RuntimeError):
        return None


def active_projects(settings: Settings, project: str | None = None) -> dict[str, Path]:
    """Revalidate known roots, looking up only the requested hash on recall."""
    policy = current_policy(settings)
    if not policy or not policy.enabled:
        return {}
    roots = policy.roots.copy()
    path = Path(settings.db_path).with_name("engineering.sqlite3")
    try:
        if policy.discover and path.is_file():
            with closing(sqlite3.connect(path.absolute().as_uri() + "?mode=ro", uri=True, timeout=0.05)) as db:
                if db.execute("SELECT 1 FROM sqlite_master WHERE name='repositories'").fetchone():
                    query = "SELECT root FROM repositories"
                    rows = db.execute(query + " WHERE project=?", (project,)) if project else db.execute(query)
                    roots.update(Path(row[0]) for row in rows)
        return {project_key(r): r for r in roots if r.resolve() == r and policy.permits(r)}
    except (ValueError, OSError, RuntimeError, sqlite3.Error):
        return {}

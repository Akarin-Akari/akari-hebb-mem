"""Workspace resolution — single source of truth for all data paths.

Precedence:
  1. HEBB_HOME env var          → explicit override
  2. ``home`` field in hebb.json or explicit config file parent dir
  3. <AHM_HOME>/memory          → unified Akari Hebb Mem home override
  4. ~/.akari-hebb-mem/memory   → global default (OS user directory)

Data files (hebb.db, knowledge_graph.json, models/) always live
in the workspace root. Paths are computed from home_dir, not configurable
separately.
"""

from __future__ import annotations

import json
import os
from pathlib import Path


def get_default_home() -> Path:
    """Return OS-appropriate default home directory.

    Uses ``<AHM_HOME>/memory`` when ``AHM_HOME`` is set, otherwise
    ``~/.akari-hebb-mem/memory``.
    """
    ahm_home = os.environ.get("AHM_HOME", "").strip()
    if ahm_home:
        return (Path(ahm_home).expanduser() / "memory").resolve()
    return Path.home() / ".akari-hebb-mem" / "memory"


def resolve_workspace(config_path: Path | None = None) -> Path:
    """Resolve the workspace root directory.

    Priority:
        1. ``HEBB_HOME`` environment variable (absolute path)
        2. ``home`` field in explicit *config_path* or discovered ``hebb.json``
        3. Parent directory of *config_path* (or found ``hebb.json``)
        4. ``<AHM_HOME>/memory`` when ``AHM_HOME`` is set
        5. ``~/.akari-hebb-mem/memory`` (auto-created if missing)

    Returns:
        Absolute ``Path`` to the workspace root. The directory is guaranteed
        to exist on return.
    """
    # 1. Explicit HEBB_HOME env var override
    env_home = os.environ.get("HEBB_HOME", "").strip()
    if env_home:
        home = Path(env_home).expanduser().resolve()
        home.mkdir(parents=True, exist_ok=True)
        return home

    # 2-3. Find config file (when AHM_HOME is set and no explicit config_path
    # was supplied, anchor discovery strictly under <AHM_HOME>/memory so an
    # isolated workspace never picks up a stray hebb.json from cwd).
    if config_path is None:
        ahm_home = os.environ.get("AHM_HOME", "").strip()
        if ahm_home:
            ahm_candidate = (Path(ahm_home).expanduser() / "memory" / "hebb.json").resolve()
            config_path = ahm_candidate if ahm_candidate.is_file() else None
        else:
            from hebb.config.loader import find_config_file

            config_path = find_config_file()

    if config_path is not None and config_path.is_file():
        # 2. Check for "home" field in config
        try:
            raw = json.loads(config_path.read_text())
            home_value = raw.get("home")
            if home_value:
                home = Path(home_value)
                if not home.is_absolute():
                    home = config_path.parent / home
                home = home.resolve()
                home.mkdir(parents=True, exist_ok=True)
                return home
        except (json.JSONDecodeError, OSError):
            pass
        # 3. Config file's parent dir is the workspace
        return config_path.parent.resolve()

    # 4-5. AHM_HOME/memory or global default (~/.akari-hebb-mem/memory)
    home = get_default_home().resolve()
    home.mkdir(parents=True, exist_ok=True)
    return home

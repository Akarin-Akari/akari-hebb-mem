"""Load .env file and resolve config paths from environment variables.

Priority: ENV vars > .env file > config.json > defaults
"""

from __future__ import annotations

import copy
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

DEFAULT_DAEMON_HOST = "127.0.0.1"
DEFAULT_DAEMON_PORT = 37801
DEFAULT_EMBEDDING_MODEL = "BAAI/bge-m3"
DEFAULT_RERANK_MODEL = "BAAI/bge-reranker-v2-m3"


def get_kb_home() -> Path:
    """Resolve the akari-mem knowledge-base home directory as an absolute path.

    If ``AKARI_MEM_HOME`` is set, use it directly.
    Otherwise use ``<AHM_HOME>/knowledge`` where ``AHM_HOME`` defaults to
    ``~/.akari-hebb-mem``.
    """
    akari_home = os.environ.get("AKARI_MEM_HOME", "").strip()
    if akari_home:
        return Path(os.path.abspath(os.path.expanduser(akari_home)))
    ahm_home = os.environ.get("AHM_HOME", "").strip()
    base = Path(os.path.abspath(os.path.expanduser(ahm_home))) if ahm_home else Path.home() / ".akari-hebb-mem"
    return base / "knowledge"


def _load_env_file(env_path: Path) -> None:
    if not env_path.is_file():
        return
    with env_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key, value = key.strip(), value.strip()
            if key:
                # Only set if not already defined (real env vars take priority)
                os.environ.setdefault(key, value)


def load_dotenv(env_path: str | Path | None = None) -> None:
    """Parse .env file (key=value) and set as env vars (won't overwrite existing)."""
    if env_path is not None:
        _load_env_file(Path(env_path))
        return

    # Load from resolved kb_home first, then package root fallback
    _load_env_file(get_kb_home() / ".env")
    pkg_env = Path(_PROJECT_ROOT) / ".env"
    if pkg_env != get_kb_home() / ".env":
        _load_env_file(pkg_env)


def _load_user_config_file() -> dict[str, Any]:
    """Load config.json from the resolved knowledge-base home if present."""
    kb_config = get_kb_home() / "config.json"
    if kb_config.is_file():
        with kb_config.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            return data
    return {}


def resolve_config(user_cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Merge env vars, user config, and defaults with priority ENV > .env > config.json > defaults.

    Args:
        user_cfg: Optional raw config dictionary. When ``None``, loads
            ``<kb_home>/config.json`` if it exists.

    Returns:
        A new resolved configuration dictionary.
    """
    kb_home = get_kb_home()
    cfg: dict[str, Any] = copy.deepcopy(user_cfg) if user_cfg is not None else _load_user_config_file()

    # Data directory: env override > user config > <kb_home>/data
    # Relative AKARI_MEM_DATA_DIR resolves from CWD; relative config.json data_dir anchors under kb_home.
    env_data_dir = os.environ.get("AKARI_MEM_DATA_DIR", "").strip()
    if env_data_dir:
        data_dir = os.path.abspath(os.path.expanduser(env_data_dir))
    else:
        raw_data_dir = str(cfg.get("data_dir", "") or "").strip()
        if raw_data_dir:
            expanded_data_dir = os.path.expanduser(raw_data_dir)
            if os.path.isabs(expanded_data_dir):
                data_dir = os.path.abspath(expanded_data_dir)
            else:
                data_dir = os.path.abspath(str(kb_home / expanded_data_dir))
        else:
            data_dir = str(kb_home / "data")
    cfg["data_dir"] = data_dir

    # Daemon settings: ENV override (AKARI_MEM_PORT) > user config > default port 37801
    raw_daemon = cfg.get("daemon")
    daemon: dict[str, Any] = dict(raw_daemon) if isinstance(raw_daemon, dict) else {}
    daemon.setdefault("host", DEFAULT_DAEMON_HOST)
    env_port = os.environ.get("AKARI_MEM_PORT", "").strip()
    if env_port:
        daemon["port"] = int(env_port)
    elif "port" not in daemon or daemon["port"] is None:
        daemon["port"] = DEFAULT_DAEMON_PORT
    else:
        daemon["port"] = int(daemon["port"])
    cfg["daemon"] = daemon

    # Embedding defaults: only fill when not explicitly specified by user config
    raw_emb = cfg.get("embedding")
    emb: dict[str, Any] = dict(raw_emb) if isinstance(raw_emb, dict) else {}
    if not emb:
        emb = {"mode": "auto", "model": DEFAULT_EMBEDDING_MODEL}
    else:
        emb.setdefault("mode", "auto")
        if str(emb.get("mode", "")).lower() in ("auto", "local", "onnx") and "model" not in emb:
            emb["model"] = DEFAULT_EMBEDDING_MODEL

    # Rerank defaults: only fill when not explicitly specified by user config
    raw_rnk = cfg.get("rerank")
    rnk: dict[str, Any] = dict(raw_rnk) if isinstance(raw_rnk, dict) else {}
    if not rnk:
        rnk = {"mode": "auto", "model": DEFAULT_RERANK_MODEL}
    else:
        rnk.setdefault("mode", "auto")
        if str(rnk.get("mode", "")).lower() in ("auto", "local") and "model" not in rnk:
            rnk["model"] = DEFAULT_RERANK_MODEL

    # Model cache directory (AKARI_MODEL_CACHE takes priority over HF_HOME; never overrides explicit cache_dir)
    cache_dir = os.environ.get("AKARI_MODEL_CACHE", "").strip() or os.environ.get("HF_HOME", "").strip()
    if cache_dir:
        cache_dir = os.path.expanduser(cache_dir)
        if "cache_dir" not in emb:
            emb["cache_dir"] = cache_dir
        if "cache_dir" not in rnk:
            rnk["cache_dir"] = cache_dir

    cfg["embedding"] = emb
    cfg["rerank"] = rnk
    cfg.setdefault("log_level", "INFO")
    return cfg


def _init_from_example(filename: str) -> bool:
    """Copy filename.example -> filename if the target doesn't exist. Returns True if copied."""
    target = os.path.join(_PROJECT_ROOT, filename)
    example = os.path.join(_PROJECT_ROOT, f"{filename}.example")
    if not os.path.exists(target) and os.path.exists(example):
        shutil.copy2(example, target)
        print(
            f"[akari-mem] Initialized '{filename}' from '{filename}.example' (please review it)",
            file=sys.stderr,
        )
        return True
    return False


def setup() -> None:
    """One-call init: copy example templates if present, load .env, setup extra lib path."""
    # Auto-initialize config files from .example templates on first run
    _init_from_example(".env")
    _init_from_example("config.json")

    load_dotenv()

    # Extra Python libs path
    extra_lib = os.environ.get("AKARI_MEM_LIBS", "")
    if extra_lib and os.path.isdir(extra_lib) and extra_lib not in sys.path:
        sys.path.append(extra_lib)

    # Package parent directory (`src/`) on path so `import akari_mem.*` resolves directly
    _src_root = os.path.dirname(_PROJECT_ROOT)
    if _src_root not in sys.path:
        sys.path.insert(0, _src_root)

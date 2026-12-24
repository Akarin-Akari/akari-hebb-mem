"""Local cross-encoder reranker via sentence-transformers."""

from __future__ import annotations

import asyncio
import logging
import os
import sys
from functools import partial
from pathlib import Path
from typing import cast

logger = logging.getLogger(__name__)

_DEFAULT_RERANK_MAX_LENGTH = 512
_DEFAULT_RERANK_BATCH_SIZE = 4
_WEIGHT_FILES = ("model.safetensors", "pytorch_model.bin")


def _read_positive_int_env(name: str, default: int) -> int:
    """Read a positive integer environment variable, falling back to ``default`` on invalid values."""
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        value = int(raw.strip())
    except ValueError:
        logger.warning("Invalid %s=%r; falling back to %d", name, raw, default)
        return default
    if value <= 0:
        logger.warning("Non-positive %s=%r; falling back to %d", name, raw, default)
        return default
    return value


def _candidate_cache_dirs() -> list[Path]:
    """Return ordered local HuggingFace cache roots to search before hitting the network."""
    roots: list[Path] = []
    seen: set[str] = set()

    def _add(raw: str | os.PathLike[str] | None) -> None:
        if not raw:
            return
        cleaned = str(raw).strip()
        if not cleaned:
            return
        expanded = str(Path(cleaned).expanduser())
        if expanded not in seen:
            seen.add(expanded)
            roots.append(Path(expanded))

    _add(os.environ.get("AKARI_MODEL_CACHE"))
    _add(os.environ.get("HF_HUB_CACHE"))
    hf_home = os.environ.get("HF_HOME", "").strip()
    if hf_home:
        _add(hf_home)
        _add(Path(hf_home) / "hub")
    try:
        from akari_mem.env_loader import resolve_config as resolve_akari_config

        cfg = resolve_akari_config()
        for section in ("rerank", "embedding"):
            sec_cfg = cfg.get(section)
            if isinstance(sec_cfg, dict):
                _add(sec_cfg.get("hf_cache_dir"))
                _add(sec_cfg.get("cache_dir"))
    except Exception:
        pass
    xdg_cache = os.environ.get("XDG_CACHE_HOME", "").strip()
    if xdg_cache:
        _add(Path(xdg_cache) / "huggingface" / "hub")
    _add(Path.home() / ".cache" / "huggingface" / "hub")
    return roots


def _resolve_local_snapshot(model_name: str) -> str | None:
    """Resolve a complete local HuggingFace snapshot directory without importing ``huggingface_hub``."""
    direct = Path(model_name).expanduser()
    if direct.is_dir() and (direct / "config.json").is_file() and any((direct / w).is_file() for w in _WEIGHT_FILES):
        return str(direct)

    repo_dir = "models--" + model_name.replace("/", "--")
    for cache_root in _candidate_cache_dirs():
        for snap_root in (cache_root / repo_dir / "snapshots", cache_root / "hub" / repo_dir / "snapshots"):
            if not snap_root.is_dir():
                continue
            try:
                snaps = sorted(p for p in snap_root.iterdir() if p.is_dir())
            except OSError:
                continue
            for snap in reversed(snaps):
                if (snap / "config.json").is_file() and any((snap / w).is_file() for w in _WEIGHT_FILES):
                    return str(snap)
    return None


def _is_cross_encoder_cached(model_name: str) -> bool:
    """Best-effort local-only check whether a CrossEncoder model (config + weights) is cached on disk."""
    if _resolve_local_snapshot(model_name) is not None:
        return True
    try:
        from huggingface_hub import try_to_load_from_cache

        if not isinstance(try_to_load_from_cache(model_name, "config.json"), (str, os.PathLike)):
            return False
        return any(
            isinstance(try_to_load_from_cache(model_name, weight), (str, os.PathLike))
            for weight in _WEIGHT_FILES
        )
    except Exception:
        return False


def _sync_hf_hub_offline(offline: bool) -> bool | None:
    """Sync ``huggingface_hub.constants.HF_HUB_OFFLINE`` if already imported; return prior value."""
    constants = sys.modules.get("huggingface_hub.constants")
    if constants is None or not hasattr(constants, "HF_HUB_OFFLINE"):
        return None
    prev = bool(getattr(constants, "HF_HUB_OFFLINE"))
    setattr(constants, "HF_HUB_OFFLINE", offline)
    return prev


class LocalReranker:
    """Cross-encoder reranker (sentence-transformers ``CrossEncoder``).

    Lazy-loads the model on construction the same way ``LocalEmbedder``
    does: prefer cached weights, drop the offline flag only if we
    actually need to download.
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-base",
        top_n: int = 30,
        hf_endpoint: str | None = None,
    ) -> None:
        if hf_endpoint:
            os.environ["HF_ENDPOINT"] = hf_endpoint
            logger.info("Reranker using HuggingFace mirror: %s", hf_endpoint)

        # Check local caches BEFORE mutating HF_HUB_OFFLINE so importing
        # huggingface_hub never latches HF_HUB_OFFLINE=True permanently when a
        # download is actually required.
        local_snapshot = _resolve_local_snapshot(model_name)
        cached = local_snapshot is not None or _is_cross_encoder_cached(model_name)
        load_target = local_snapshot or model_name

        old_offline = os.environ.get("HF_HUB_OFFLINE")
        prev_hub_const: bool | None = None
        if cached:
            logger.info("Loading cached reranker model: %s", load_target)
            os.environ["HF_HUB_OFFLINE"] = "1"
            prev_hub_const = _sync_hf_hub_offline(True)
        else:
            logger.info("Downloading reranker model: %s (first time, may take a while)", model_name)
            # Force the offline flag off for the actual load — even if the
            # caller's env had HF_HUB_OFFLINE=1 (e.g. the eval harness sets
            # it on the server subprocess for reproducibility).
            os.environ.pop("HF_HUB_OFFLINE", None)
            prev_hub_const = _sync_hf_hub_offline(False)

        from hebb.utils.device import device_model_kwargs, ensure_hf_hub_compat

        ensure_hf_hub_compat()
        from sentence_transformers import CrossEncoder
        from torch.nn import Sigmoid

        model_kwargs = device_model_kwargs()
        try:
            # No explicit max_length: CrossEncoder truncates long (query,
            # content) pairs to the tokenizer's model_max_length, which is the
            # model's own context window (512 for bge-reranker-base). Setting it
            # by hand only risks exceeding the model's position-embedding cap.
            self._model = (
                CrossEncoder(load_target, model_kwargs=model_kwargs)
                if model_kwargs
                else CrossEncoder(load_target)
            )
        finally:
            # Always restore the caller's original offline setting,
            # regardless of which path we took above.
            if old_offline is None:
                os.environ.pop("HF_HUB_OFFLINE", None)
            else:
                os.environ["HF_HUB_OFFLINE"] = old_offline
            if prev_hub_const is not None:
                _sync_hf_hub_offline(prev_hub_const)

        # Cap very large model context windows (e.g. bge-reranker-v2-m3's 8192)
        # unless overridden via HEBB_RERANK_MAX_LENGTH, so O(L^2) attention does
        # not exhaust memory on CUDA/MPS/CPU when reranking long memories.
        max_length_cap = _read_positive_int_env("HEBB_RERANK_MAX_LENGTH", _DEFAULT_RERANK_MAX_LENGTH)
        current_max = self._model.max_length
        if max_length_cap > 0 and (current_max is None or current_max > max_length_cap):
            self._model.max_length = max_length_cap

        # Cross-encoders emit raw logits on an arbitrary scale. Apply sigmoid
        # so scores land in [0, 1] — consistent with the no-rerank composite,
        # so a single min_score / threshold scale works in both modes. Sigmoid
        # is monotonic, so the rerank ordering is unchanged.
        self._activation = Sigmoid()
        self._model_name = model_name
        self._top_n = top_n
        self._batch_size = _read_positive_int_env("HEBB_RERANK_BATCH_SIZE", _DEFAULT_RERANK_BATCH_SIZE)
        logger.info(
            "Reranker ready: %s (top_n=%d, max_length=%s, batch_size=%d)",
            model_name,
            top_n,
            self._model.max_length,
            self._batch_size,
        )

    @property
    def top_n(self) -> int:
        return self._top_n

    @property
    def provider_name(self) -> str:
        return "local"

    @property
    def model_name(self) -> str:
        return self._model_name

    def _predict_sync(self, pairs: list[list[str]]) -> list[float]:
        from hebb.utils.device import release_device_cache

        try:
            result = self._model.predict(
                pairs,
                batch_size=self._batch_size,
                activation_fn=self._activation,
                convert_to_numpy=True,
            )
            return cast("list[float]", result.tolist())
        finally:
            release_device_cache()

    async def score(self, query: str, candidates: list[str]) -> list[float]:
        if not candidates:
            return []
        pairs = [[query, c] for c in candidates]
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, partial(self._predict_sync, pairs))

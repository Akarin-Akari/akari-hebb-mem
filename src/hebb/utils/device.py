"""Device and dtype helpers for local sentence-transformers inference."""

from __future__ import annotations

from typing import Any


def ensure_hf_hub_compat() -> None:
    """Restore ``huggingface_hub.utils.httpx`` when missing in huggingface-hub >= 1.16.

    ``datasets<=5.2`` imports ``httpx`` from ``huggingface_hub.utils`` during
    ``sentence_transformers`` import, which otherwise fails with ``ImportError``
    when both packages are present in the same environment.
    """
    try:
        import httpx
        import huggingface_hub.utils as hf_utils

        if not hasattr(hf_utils, "httpx"):
            hf_utils.httpx = httpx  # type: ignore[attr-defined]
    except ImportError:
        pass


def device_model_kwargs() -> dict[str, Any]:
    """Return ``torch_dtype=float16`` on CUDA or Apple Silicon MPS, else ``{}`` on CPU.

    Callers MUST omit ``model_kwargs`` when this returns an empty dict because
    older ``sentence-transformers`` versions raise on an empty ``model_kwargs``.

    Returns:
        Dict with ``torch_dtype: torch.float16`` on CUDA/MPS, or empty dict on CPU.
    """
    try:
        import torch

        if hasattr(torch, "cuda") and torch.cuda.is_available():
            return {"torch_dtype": torch.float16}
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return {"torch_dtype": torch.float16}
    except Exception:
        pass
    return {}


def release_device_cache() -> None:
    """Flush unused PyTorch CUDA or MPS allocator blocks after heavy inference batches."""
    try:
        import torch

        if hasattr(torch, "cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            torch.mps.empty_cache()
    except Exception:
        pass


def mps_model_kwargs() -> dict[str, Any]:
    """Backward-compatible alias for :func:`device_model_kwargs`."""
    return device_model_kwargs()


def release_mps_cache() -> None:
    """Backward-compatible alias for :func:`release_device_cache`."""
    release_device_cache()

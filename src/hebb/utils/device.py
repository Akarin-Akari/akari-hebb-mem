"""Device and dtype helpers for local sentence-transformers inference."""

from __future__ import annotations

from typing import Any


def mps_model_kwargs() -> dict[str, Any]:
    """Return ``torch_dtype=float16`` kwargs on Apple Silicon MPS to halve memory and speed up inference."""
    try:
        import torch

        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return {"torch_dtype": torch.float16}
    except Exception:
        pass
    return {}


def release_mps_cache() -> None:
    """Flush unused PyTorch MPS allocator blocks after heavy inference batches."""
    try:
        import torch

        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            torch.mps.empty_cache()
    except Exception:
        pass

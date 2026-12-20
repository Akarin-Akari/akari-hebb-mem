"""Unit tests for unified CUDA / MPS / CPU device contract."""

from __future__ import annotations

import sys
import types

import pytest


def _make_fake_torch(*, cuda: bool = False, mps: bool = False) -> tuple[types.ModuleType, list[str]]:
    cleared: list[str] = []
    fake_torch = types.ModuleType("torch")
    fake_torch.float16 = "torch.float16"  # type: ignore[attr-defined]

    cuda_ns = types.SimpleNamespace(
        is_available=lambda: cuda,
        empty_cache=lambda: cleared.append("cuda"),
    )
    mps_backend_ns = types.SimpleNamespace(is_available=lambda: mps)
    backends_ns = types.SimpleNamespace(mps=mps_backend_ns)
    mps_ns = types.SimpleNamespace(empty_cache=lambda: cleared.append("mps"))

    fake_torch.cuda = cuda_ns  # type: ignore[attr-defined]
    fake_torch.backends = backends_ns  # type: ignore[attr-defined]
    fake_torch.mps = mps_ns  # type: ignore[attr-defined]
    return fake_torch, cleared


def test_device_model_kwargs_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    from hebb.utils.device import device_model_kwargs

    fake_torch, _ = _make_fake_torch(cuda=True, mps=False)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    assert device_model_kwargs() == {"torch_dtype": "torch.float16"}


def test_device_model_kwargs_mps(monkeypatch: pytest.MonkeyPatch) -> None:
    from hebb.utils.device import device_model_kwargs

    fake_torch, _ = _make_fake_torch(cuda=False, mps=True)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    assert device_model_kwargs() == {"torch_dtype": "torch.float16"}


def test_device_model_kwargs_cpu_returns_empty_dict(monkeypatch: pytest.MonkeyPatch) -> None:
    from hebb.utils.device import device_model_kwargs

    fake_torch, _ = _make_fake_torch(cuda=False, mps=False)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    assert device_model_kwargs() == {}


def test_release_device_cache_dispatches_per_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    from hebb.utils.device import release_device_cache

    fake_cuda, cleared_cuda = _make_fake_torch(cuda=True, mps=False)
    monkeypatch.setitem(sys.modules, "torch", fake_cuda)
    release_device_cache()
    assert cleared_cuda == ["cuda"]

    fake_mps, cleared_mps = _make_fake_torch(cuda=False, mps=True)
    monkeypatch.setitem(sys.modules, "torch", fake_mps)
    release_device_cache()
    assert cleared_mps == ["mps"]

    fake_cpu, cleared_cpu = _make_fake_torch(cuda=False, mps=False)
    monkeypatch.setitem(sys.modules, "torch", fake_cpu)
    release_device_cache()
    assert cleared_cpu == []

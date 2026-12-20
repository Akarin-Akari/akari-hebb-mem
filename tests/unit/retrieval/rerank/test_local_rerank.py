"""Unit tests for LocalReranker eval-budget safeguards and device cache release."""

from __future__ import annotations

import sys
import types
from typing import Any

import numpy as np
import pytest


def _install_fake_rerank_deps(
    monkeypatch: pytest.MonkeyPatch,
    *,
    init_calls: list[dict[str, Any]],
    predict_calls: list[dict[str, Any]],
    model_max_length: int | None = 8192,
    raise_on_predict: bool = False,
) -> None:
    class FakeCrossEncoder:
        def __init__(self, model_name: str, **kwargs: Any) -> None:
            init_calls.append({"model_name": model_name, "kwargs": kwargs})
            self.max_length = model_max_length

        def predict(self, pairs: list[list[str]], **kwargs: Any) -> np.ndarray:
            predict_calls.append({"pairs": pairs, "kwargs": kwargs})
            if raise_on_predict:
                raise RuntimeError("boom")
            return np.array([0.8] * len(pairs), dtype=np.float32)

    class FakeSigmoid:
        pass

    fake_st = types.ModuleType("sentence_transformers")
    fake_st.CrossEncoder = FakeCrossEncoder  # type: ignore[attr-defined]

    fake_torch_nn = types.ModuleType("torch.nn")
    fake_torch_nn.Sigmoid = FakeSigmoid  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_st)
    monkeypatch.setitem(sys.modules, "torch.nn", fake_torch_nn)


def test_local_reranker_defaults_and_invalid_env_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    from hebb.retrieval.rerank import local as local_mod
    from hebb.utils import device as device_mod

    init_calls: list[dict[str, Any]] = []
    predict_calls: list[dict[str, Any]] = []
    _install_fake_rerank_deps(monkeypatch, init_calls=init_calls, predict_calls=predict_calls)
    monkeypatch.setattr(local_mod, "_is_cross_encoder_cached", lambda _name: True)
    monkeypatch.setattr(device_mod, "device_model_kwargs", lambda: {}, raising=False)

    monkeypatch.setenv("HEBB_RERANK_MAX_LENGTH", "not-a-number")
    monkeypatch.setenv("HEBB_RERANK_BATCH_SIZE", "0")

    reranker = local_mod.LocalReranker(model_name="BAAI/bge-reranker-v2-m3")
    assert reranker._model.max_length == 512
    assert reranker._batch_size == 4
    # Empty model_kwargs must NOT be passed to CrossEncoder (older sentence-transformers raises).
    assert init_calls[0]["kwargs"] == {}


def test_local_reranker_custom_env_and_device_kwargs(monkeypatch: pytest.MonkeyPatch) -> None:
    from hebb.retrieval.rerank import local as local_mod
    from hebb.utils import device as device_mod

    init_calls: list[dict[str, Any]] = []
    predict_calls: list[dict[str, Any]] = []
    _install_fake_rerank_deps(monkeypatch, init_calls=init_calls, predict_calls=predict_calls)
    monkeypatch.setattr(local_mod, "_is_cross_encoder_cached", lambda _name: True)
    monkeypatch.setattr(device_mod, "device_model_kwargs", lambda: {"torch_dtype": "fp16"}, raising=False)

    monkeypatch.setenv("HEBB_RERANK_MAX_LENGTH", "256")
    monkeypatch.setenv("HEBB_RERANK_BATCH_SIZE", "2")

    reranker = local_mod.LocalReranker(model_name="BAAI/bge-reranker-v2-m3")
    assert reranker._model.max_length == 256
    assert reranker._batch_size == 2
    assert init_calls[0]["kwargs"] == {"model_kwargs": {"torch_dtype": "fp16"}}


def test_local_reranker_releases_device_cache_even_on_error(monkeypatch: pytest.MonkeyPatch) -> None:
    from hebb.retrieval.rerank import local as local_mod
    from hebb.utils import device as device_mod

    init_calls: list[dict[str, Any]] = []
    predict_calls: list[dict[str, Any]] = []
    released: list[bool] = []
    _install_fake_rerank_deps(
        monkeypatch,
        init_calls=init_calls,
        predict_calls=predict_calls,
        raise_on_predict=True,
    )
    monkeypatch.setattr(local_mod, "_is_cross_encoder_cached", lambda _name: True)
    monkeypatch.setattr(device_mod, "device_model_kwargs", lambda: {}, raising=False)
    monkeypatch.setattr(device_mod, "release_device_cache", lambda: released.append(True), raising=False)

    reranker = local_mod.LocalReranker()
    with pytest.raises(RuntimeError, match="boom"):
        reranker._predict_sync([["q", "doc"]])

    assert released == [True]

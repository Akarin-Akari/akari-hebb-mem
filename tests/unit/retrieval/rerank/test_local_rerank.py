"""Unit tests for LocalReranker eval-budget safeguards and device cache release."""

from __future__ import annotations

import sys
import types
from pathlib import Path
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


def test_local_reranker_no_hf_hub_offline_latch_on_uncached_download(monkeypatch: pytest.MonkeyPatch) -> None:
    """Uncached CrossEncoder download must not poison HF_HUB_OFFLINE at huggingface_hub import time."""
    import os

    from hebb.retrieval.rerank import local as local_mod
    from hebb.utils import device as device_mod

    observed: dict[str, Any] = {}

    fake_hub_constants = types.ModuleType("huggingface_hub.constants")
    fake_hub_constants.HF_HUB_OFFLINE = False  # type: ignore[attr-defined]

    def fake_is_cached(_name: str) -> bool:
        # Simulate huggingface_hub importing during cache check: HF_HUB_OFFLINE must NOT be "1" yet.
        observed["env_during_cache_check"] = os.environ.get("HF_HUB_OFFLINE")
        return False

    class InspectingCrossEncoder:
        def __init__(self, model_name: str, **kwargs: Any) -> None:
            observed["env_during_load"] = os.environ.get("HF_HUB_OFFLINE")
            observed["const_during_load"] = fake_hub_constants.HF_HUB_OFFLINE
            observed["load_target"] = model_name
            self.max_length = 512

    fake_st = types.ModuleType("sentence_transformers")
    fake_st.CrossEncoder = InspectingCrossEncoder  # type: ignore[attr-defined]
    fake_torch_nn = types.ModuleType("torch.nn")
    fake_torch_nn.Sigmoid = lambda: None  # type: ignore[attr-defined]

    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.setitem(sys.modules, "huggingface_hub.constants", fake_hub_constants)
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_st)
    monkeypatch.setitem(sys.modules, "torch.nn", fake_torch_nn)
    monkeypatch.setattr(local_mod, "_resolve_local_snapshot", lambda _n: None)
    monkeypatch.setattr(local_mod, "_is_cross_encoder_cached", fake_is_cached)
    monkeypatch.setattr(device_mod, "device_model_kwargs", lambda: {}, raising=False)

    local_mod.LocalReranker(model_name="BAAI/bge-reranker-base")
    assert observed["env_during_cache_check"] is None
    assert observed["env_during_load"] is None
    assert observed["const_during_load"] is False
    assert os.environ.get("HF_HUB_OFFLINE") is None


def test_local_reranker_resolves_akari_model_cache_snapshot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """AKARI_MODEL_CACHE snapshot directory is detected locally and passed straight to CrossEncoder."""
    from hebb.retrieval.rerank import local as local_mod
    from hebb.utils import device as device_mod

    snap = tmp_path / "models--BAAI--bge-reranker-v2-m3" / "snapshots" / "abc123"
    snap.mkdir(parents=True)
    (snap / "config.json").write_text("{}", encoding="utf-8")
    (snap / "model.safetensors").write_bytes(b"weights")

    monkeypatch.setenv("AKARI_MODEL_CACHE", str(tmp_path))
    assert local_mod._resolve_local_snapshot("BAAI/bge-reranker-v2-m3") == str(snap)
    assert local_mod._is_cross_encoder_cached("BAAI/bge-reranker-v2-m3") is True

    init_calls: list[dict[str, Any]] = []
    predict_calls: list[dict[str, Any]] = []
    _install_fake_rerank_deps(monkeypatch, init_calls=init_calls, predict_calls=predict_calls)
    monkeypatch.setattr(device_mod, "device_model_kwargs", lambda: {}, raising=False)

    local_mod.LocalReranker(model_name="BAAI/bge-reranker-v2-m3")
    assert init_calls[0]["model_name"] == str(snap)


@pytest.mark.asyncio
async def test_knowledge_reranker_and_factory_auto_delegation(monkeypatch: pytest.MonkeyPatch) -> None:
    """When embedding_provider='knowledge', create_reranker auto-delegates to sidecar KnowledgeReranker."""
    from hebb.config.settings import Settings
    from hebb.retrieval.rerank import KnowledgeReranker, create_reranker

    settings = Settings(
        embedding_provider="knowledge",
        akari_mem_url="http://127.0.0.1:37801",
    )
    reranker = create_reranker(settings)
    assert isinstance(reranker, KnowledgeReranker)
    assert reranker.provider_name == "knowledge"

    class _FakeResp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            return {"scores": [0.92, 0.01], "model": "BAAI/bge-reranker-v2-m3"}

    class _FakeAsyncClient:
        is_closed = False

        async def post(self, url: str, json: dict[str, Any], timeout: float) -> _FakeResp:
            assert url == "http://127.0.0.1:37801/rerank"
            assert json == {"query": "tea", "documents": ["oolong tea", "server log"]}
            return _FakeResp()

        async def aclose(self) -> None:
            self.is_closed = True

    monkeypatch.setattr(reranker, "_get_client", lambda: _FakeAsyncClient())
    scores = await reranker.score("tea", ["oolong tea", "server log"])
    assert scores == pytest.approx([0.92, 0.01])
    assert reranker.model_name == "BAAI/bge-reranker-v2-m3"
    await reranker.aclose()

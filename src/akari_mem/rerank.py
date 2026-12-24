"""
Rerank module for akari-mem-mcp.

Two-stage retrieval: first retrieve candidates via hybrid (vector + FTS5) search,
then re-score with a cross-encoder reranker for higher precision.

Supports 6 modes:
1. AUTO      — prefers PyTorch MPS/CUDA (BAAI/bge-reranker-v2-m3 FP16) if torch is installed,
               else unquantized FP32/FP16 ONNX on Apple Silicon AMX (8 threads)
2. LOCAL     — cross-encoder via sentence-transformers (PyTorch MPS/CUDA/CPU)
3. ONNX      — custom onnxruntime cross-encoder (supports full FP32/FP16 on Apple AMX or CUDA)
4. FASTEMBED — cross-encoder via FastEmbed ONNX
5. API       — Jina/Cohere rerank API
6. NONE      — disabled, pass-through
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import threading
from abc import ABC, abstractmethod
from typing import Any

logger = logging.getLogger("akari-mem.rerank")

_RERANK_QUERY_TOKEN_RE = re.compile(r"[A-Za-z0-9_.\-]{2,}|[一-鿿]{2,6}")
_RERANK_WINDOW_CHARS = 1200


def _build_rerank_passage(query: str, title: str, text: str, max_chars: int = _RERANK_WINDOW_CHARS) -> str:
    """Build a cross-encoder passage preserving title/head plus any deep query-matched window.

    Cross-encoders with ``max_length=512`` silently drop content beyond the first
    ~600–1200 characters. For long KB documents, anchoring a window around deep
    query matches (e.g. an identifier past char 2500) lets the reranker score the
    actually relevant section without mutating the stored document text.
    """
    full = f"{title}\n{text}" if title else text
    if len(full) <= max_chars:
        return full

    head_budget = min(300, max_chars // 3)
    tail_budget = max_chars - head_budget - 8
    raw_tokens = [t for t in _RERANK_QUERY_TOKEN_RE.findall(query) if len(t) >= 2]
    best_pos = -1
    if raw_tokens and tail_budget > 100:
        head_lower = full[:head_budget].lower()
        tail_region = full[head_budget:].lower()
        novel = sorted((t for t in raw_tokens if t.lower() not in head_lower), key=len, reverse=True)
        for tok in [*novel, *[t for t in raw_tokens if t.lower() in head_lower]]:
            pos = tail_region.find(tok.lower())
            if pos != -1:
                best_pos = head_budget + pos
                break

    if best_pos == -1 or best_pos <= head_budget + 80:
        return full[:max_chars]

    head = full[:head_budget].rstrip()
    win_start = max(head_budget, best_pos - tail_budget // 3)
    win_end = min(len(full), win_start + tail_budget)
    snippet = full[win_start:win_end].strip()
    return f"{head}\n...\n{snippet}"


def _clamp_prob(score: float) -> float:
    """Clamp a finite probability score into ``[0.0, 1.0]``."""
    if not math.isfinite(score):
        return 0.0
    return max(0.0, min(1.0, float(score)))


def _sigmoid_prob(logit: float) -> float:
    """Convert an unbounded cross-encoder logit into a ``[0.0, 1.0]`` probability."""
    if not math.isfinite(logit):
        return 0.0
    if logit >= 0.0:
        return 1.0 / (1.0 + math.exp(-logit))
    exp_x = math.exp(logit)
    return exp_x / (1.0 + exp_x)


def _default_hf_cache_dir() -> str:
    """Resolve default model cache directory from env or standard HuggingFace cache."""
    for env_key in ("AKARI_MODEL_CACHE", "HF_HOME"):
        val = os.environ.get(env_key, "").strip()
        if val:
            return val
    xdg_cache = os.environ.get("XDG_CACHE_HOME", "").strip()
    if xdg_cache:
        return os.path.join(xdg_cache, "huggingface", "hub")
    return os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub")


def _has_torch_st() -> bool:
    """Return True if both torch and sentence_transformers are importable."""
    from akari_mem.embeddings import ensure_hf_hub_compat

    ensure_hf_hub_compat()
    try:
        import sentence_transformers  # noqa: F401
        import torch  # noqa: F401

        return True
    except ImportError:
        return False


def _resolve_hf_snapshot(model_name: str, cache_dir: str | None) -> str:
    """Resolve a HuggingFace Hub cache directory (`models--ORG--NAME/snapshots/<hash>`) to local path."""
    if not cache_dir:
        return model_name
    if os.path.isdir(model_name):
        return model_name
    repo_dir = "models--" + model_name.replace("/", "--")
    for snap_root in (
        os.path.join(cache_dir, repo_dir, "snapshots"),
        os.path.join(cache_dir, "hub", repo_dir, "snapshots"),
    ):
        if os.path.isdir(snap_root):
            snaps = sorted(d for d in os.listdir(snap_root) if os.path.isdir(os.path.join(snap_root, d)))
            for d in reversed(snaps):
                cand = os.path.join(snap_root, d)
                if os.path.exists(os.path.join(cand, "config.json")) and (
                    os.path.exists(os.path.join(cand, "pytorch_model.bin"))
                    or os.path.exists(os.path.join(cand, "model.safetensors"))
                ):
                    return cand
            if snaps:
                return os.path.join(snap_root, snaps[0])
    return model_name


class Reranker(ABC):
    """Abstract base for rerankers."""

    @abstractmethod
    def rerank(self, query: str, documents: list[dict[str, Any]], top_k: int = 5) -> list[dict[str, Any]]:
        """Re-score and re-order documents by relevance to query."""
        ...

    def score_texts(self, query: str, texts: list[str]) -> list[float]:
        """Score raw passages against ``query`` on a ``[0.0, 1.0]`` probability scale, preserving order."""
        if not texts:
            return []
        docs: list[dict[str, Any]] = [{"_idx": i, "title": "", "text": text} for i, text in enumerate(texts)]
        ranked = self.rerank(query, docs, top_k=len(docs))
        scores = [0.0] * len(texts)
        for item in ranked:
            idx = int(item["_idx"])
            scores[idx] = _clamp_prob(float(item.get("rerank_score", 0.0)))
        return scores

    @property
    @abstractmethod
    def model_name(self) -> str: ...


class LocalReranker(Reranker):
    """
    Local cross-encoder reranker via sentence-transformers (PyTorch native).
    Recommended: BAAI/bge-reranker-v2-m3 (multilingual SOTA, 568M params).
    Supports Apple Silicon Metal (MPS FP16), NVIDIA CUDA (BF16/FP16), and CPU,
    with thread-safe locking and idle-unload memory reclamation.
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        cache_dir: str | None = None,
        device: str | None = None,
        max_length: int = 512,
        batch_size: int = 32,
    ):
        self._model_name = model_name
        self._cache_dir = cache_dir or _default_hf_cache_dir()
        self._device = device  # None or "auto" = auto-detect
        self._max_length = int(max_length)
        self._batch_size = int(batch_size)
        self._model = None
        self._lock = threading.Lock()

    def _resolve_device(self) -> str:
        """Resolve device: explicit > env > auto-detect (CUDA > MPS > CPU)."""
        try:
            import torch
        except ImportError:
            return "cpu"

        requested = self._device or os.environ.get("AKARI_DEVICE") or "auto"
        requested = requested.lower()

        if requested == "cuda" and torch.cuda.is_available():
            return "cuda"
        if requested == "mps" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        if requested == "cpu":
            return "cpu"

        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def _resolve_dtype(self, device: str):
        """Pick optimal dtype: MPS -> FP16, CUDA -> BF16/FP16, CPU -> FP32."""
        try:
            import torch

            if device == "mps":
                return torch.float16
            if device == "cuda":
                return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        except Exception:
            pass
        return None

    def _load(self):
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            device = self._resolve_device()
            dtype = self._resolve_dtype(device)
            dtype_name = str(dtype).split(".")[-1] if dtype else "fp32"
            resolved_path = _resolve_hf_snapshot(self._model_name, self._cache_dir)
            logger.info(
                f"Loading LocalReranker: {self._model_name} (path={resolved_path}) "
                f"on device={device}, dtype={dtype_name}, max_length={self._max_length} ..."
            )
            from akari_mem.embeddings import ensure_hf_hub_compat

            ensure_hf_hub_compat()
            try:
                from sentence_transformers import CrossEncoder
            except ImportError:
                raise RuntimeError(
                    "sentence-transformers not installed. Run: uv pip install torch sentence-transformers"
                )
            try:
                import torch

                torch.set_num_threads(8)
            except Exception:
                pass
            model_kwargs = {"torch_dtype": dtype} if dtype is not None else {}
            try:
                self._model = CrossEncoder(
                    resolved_path,
                    max_length=self._max_length,
                    device=device,
                    model_kwargs=model_kwargs,
                )
            except TypeError:
                self._model = CrossEncoder(
                    resolved_path,
                    max_length=self._max_length,
                    device=device,
                    automodel_args=model_kwargs,
                )
            logger.info(
                f"LocalReranker ready: model={self._model_name}, device={device}, "
                f"dtype={dtype_name}, max_length={self._max_length}"
            )

    def rerank(self, query: str, documents: list[dict[str, Any]], top_k: int = 5) -> list[dict[str, Any]]:
        self._load()

        if not documents:
            return []

        pairs = [(query, _build_rerank_passage(query, str(doc.get("title", "")), str(doc.get("text", "")))) for doc in documents]

        with self._lock:
            scores = self._model.predict(
                pairs,
                batch_size=self._batch_size,
                show_progress_bar=False,
            )

        for i, doc in enumerate(documents):
            # CrossEncoder.predict() already applies Sigmoid() for num_labels=1.
            doc["rerank_score"] = _clamp_prob(float(scores[i]))

        reranked = sorted(documents, key=lambda d: d["rerank_score"], reverse=True)
        return reranked[:top_k]

    def score_texts(self, query: str, texts: list[str]) -> list[float]:
        """Score raw passages directly without synthetic title newlines."""
        self._load()
        if not texts:
            return []
        pairs = [(query, _build_rerank_passage(query, "", text)) for text in texts]
        with self._lock:
            scores = self._model.predict(
                pairs,
                batch_size=self._batch_size,
                show_progress_bar=False,
            )
        return [_clamp_prob(float(score)) for score in scores]

    @property
    def model_name(self) -> str:
        return self._model_name

    def is_loaded(self) -> bool:
        return self._model is not None

    def unload(self) -> None:
        import gc

        with self._lock:
            if self._model is None:
                return
            logger.info(f"Unloading LocalReranker ({self._model_name}) to free Unified Memory/VRAM...")
            self._model = None
        gc.collect()
        try:
            import torch

            if hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
                torch.mps.empty_cache()
            elif torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


class APIReranker(Reranker):
    """Online reranker via Jina/Cohere-compatible API."""

    def __init__(
        self,
        api_url: str,
        api_key: str,
        model_name: str = "jina-reranker-v2-base-multilingual",
    ):
        self._api_url = api_url.rstrip("/")
        self._api_key = api_key
        self._model_name = model_name

    def rerank(self, query: str, documents: list[dict[str, Any]], top_k: int = 5) -> list[dict[str, Any]]:
        import urllib.request

        doc_texts = [f"{d['title']}\n{d['text']}" for d in documents]

        payload = json.dumps(
            {
                "model": self._model_name,
                "query": query,
                "documents": doc_texts,
                "top_n": top_k,
            }
        ).encode("utf-8")

        req = urllib.request.Request(
            self._api_url,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self._api_key}",
            },
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            result = json.loads(resp.read())

        reranked = []
        for item in result.get("results", []):
            idx = item["index"]
            doc = documents[idx].copy()
            doc["rerank_score"] = item.get("relevance_score", 0.0)
            reranked.append(doc)

        return reranked

    @property
    def model_name(self) -> str:
        return self._model_name


class FastEmbedReranker(Reranker):
    """Lightweight ONNX-based cross-encoder reranker via FastEmbed (by Qdrant)."""

    def __init__(
        self,
        model_name: str = "jinaai/jina-reranker-v2-base-multilingual",
        cache_dir: str | None = None,
        device: str = "cpu",
    ):
        self._model_name = model_name
        self._cache_dir = cache_dir or _default_hf_cache_dir()
        self._device = (device or "cpu").lower()
        self._model = None

    def _load(self):
        if self._model is None:
            use_cuda = self._device == "cuda"
            logger.info(f"Loading FastEmbed reranker: {self._model_name} on device={'cuda' if use_cuda else 'cpu'} ...")
            try:
                from fastembed.rerank.cross_encoder import TextCrossEncoder
            except ImportError:
                raise RuntimeError("fastembed not installed. Run: pip install fastembed")
            self._model = TextCrossEncoder(
                model_name=self._model_name,
                cache_dir=self._cache_dir,
                cuda=use_cuda,
            )
            import gc as _gc

            _gc.collect()
            logger.info(f"FastEmbed reranker loaded (device={'cuda' if use_cuda else 'cpu'}).")

    def rerank(self, query: str, documents: list[dict[str, Any]], top_k: int = 5) -> list[dict[str, Any]]:
        self._load()

        if not documents:
            return []

        passages = [f"{doc['title']}\n{doc['text']}" for doc in documents]
        scores = list(self._model.rerank(query, passages))

        for i, doc in enumerate(documents):
            doc["rerank_score"] = _sigmoid_prob(float(scores[i]))

        reranked = sorted(documents, key=lambda d: d["rerank_score"], reverse=True)
        return reranked[:top_k]

    @property
    def model_name(self) -> str:
        return self._model_name

    def is_loaded(self) -> bool:
        return self._model is not None

    def unload(self) -> None:
        import gc

        if self._model is None:
            return
        logger.info(f"Unloading FastEmbed reranker ({self._model_name})...")
        self._model = None
        gc.collect()


class OnnxReranker(Reranker):
    """
    Custom ONNX cross-encoder reranker with Apple Silicon AMX (FP32/FP16)
    and NVIDIA CUDA support.

    On Apple Silicon (M-series), setting `prefer_int8=False, prefer_fp32=True`
    loads the unquantized `model.onnx` (FP32) or `model_fp16.onnx`
    instead of the x86 AVX-512 VNNI `model_int8.onnx`, restoring full
    cross-encoder precision while running across 8 CPU/AMX threads.
    """

    def __init__(
        self,
        model_name: str = "jinaai/jina-reranker-v2-base-multilingual",
        cache_dir: str | None = None,
        device: str = "cpu",
        max_length: int = 512,
        gpu_mem_limit_gb: float = 1.5,
        prefer_int8: bool = False,
        prefer_fp32: bool = True,
        cpu_threads: int = 8,
    ):
        self._model_name = model_name
        self._cache_dir = cache_dir or _default_hf_cache_dir()
        self._device = (device or "cpu").lower()
        self._max_length = int(max_length)
        self._gpu_mem_limit_bytes = int(gpu_mem_limit_gb * 1024 * 1024 * 1024)
        self._prefer_int8 = bool(prefer_int8)
        self._prefer_fp32 = bool(prefer_fp32)
        self._cpu_threads = int(cpu_threads)
        self._session = None
        self._tokenizer = None
        self._output_name: str | None = None
        self._needs_token_type_ids: bool = False
        self._variant: str | None = None

    def _find_artifacts(self):
        """
        Locate ONNX + tokenizer in fastembed / HuggingFace-style cache.

        Variant precedence:
        - prefer_int8=True (legacy x86 AVX-512 mode): int8 > fp16 > fp32
        - prefer_fp32=True (Apple Silicon AMX full-precision mode): fp32 > fp16 > int8
        - default (CUDA / FP16 mode): fp16 > fp32 > int8
        """
        repo_dir = "models--" + self._model_name.replace("/", "--")
        snap_root = os.path.join(self._cache_dir, repo_dir, "snapshots")
        if not os.path.isdir(snap_root):
            hub_snap_root = os.path.join(self._cache_dir, "hub", repo_dir, "snapshots")
            if os.path.isdir(hub_snap_root):
                snap_root = hub_snap_root
            else:
                raise FileNotFoundError(f"Reranker cache not found: {snap_root}. Set rerank.cache_dir in config.json.")
        snaps = sorted(d for d in os.listdir(snap_root) if os.path.isdir(os.path.join(snap_root, d)))
        if not snaps:
            raise FileNotFoundError(f"No snapshots under {snap_root}")
        snap_dir = os.path.join(snap_root, snaps[-1])
        onnx_dir = os.path.join(snap_dir, "onnx")

        int8_file = os.path.join(onnx_dir, "model_int8.onnx")
        fp16_file = os.path.join(onnx_dir, "model_fp16.onnx")
        fp32_file = os.path.join(onnx_dir, "model.onnx")

        if self._prefer_int8:
            candidates = [
                (int8_file, "int8"),
                (fp16_file, "fp16"),
                (fp32_file, "fp32"),
            ]
        elif self._prefer_fp32:
            candidates = [
                (fp32_file, "fp32"),
                (fp16_file, "fp16"),
                (int8_file, "int8"),
            ]
        else:
            candidates = [
                (fp16_file, "fp16"),
                (fp32_file, "fp32"),
                (int8_file, "int8"),
            ]

        onnx_file = None
        for path, label in candidates:
            if os.path.exists(path):
                onnx_file = path
                self._variant = label
                break
        if onnx_file is None:
            raise FileNotFoundError(
                f"No ONNX variant found in {onnx_dir} (looked for model.onnx / model_fp16.onnx / model_int8.onnx)."
            )

        tok_file = os.path.join(snap_dir, "tokenizer.json")
        if not os.path.exists(tok_file):
            raise FileNotFoundError(f"tokenizer.json not found: {tok_file}")
        return onnx_file, tok_file

    def _load(self):
        if self._session is not None:
            return

        def _tr(msg: str) -> None:
            try:
                import time as _t

                _p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "warmup.log")
                with open(_p, "a", encoding="utf-8") as _f:
                    _f.write(f"[{_t.strftime('%H:%M:%S')}] [onnx-rerank-load] {msg}\n")
                    _f.flush()
            except Exception:
                pass

        _tr(f"start (model={self._model_name}, device={self._device})")

        import onnxruntime as ort

        ort.set_default_logger_severity(3)

        onnx_file, tok_file = self._find_artifacts()
        _tr(f"artifacts onnx={onnx_file} (variant={self._variant})")

        from tokenizers import Tokenizer as _FastTok

        self._tokenizer = _FastTok.from_file(tok_file)
        self._tokenizer.enable_padding(pad_id=1, pad_token="<pad>")
        self._tokenizer.enable_truncation(max_length=self._max_length)
        _tr("tokenizer ready")

        providers: list = []
        avail_providers = set(ort.get_available_providers())
        if self._device == "cuda" and "CUDAExecutionProvider" in avail_providers:
            providers.append(
                (
                    "CUDAExecutionProvider",
                    {
                        "device_id": 0,
                        "arena_extend_strategy": "kSameAsRequested",
                        "cudnn_conv_algo_search": "HEURISTIC",
                        "cudnn_conv_use_max_workspace": "0",
                        "do_copy_in_default_stream": True,
                        "gpu_mem_limit": str(self._gpu_mem_limit_bytes),
                    },
                )
            )
        providers.append("CPUExecutionProvider")

        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
        sess_options.enable_mem_pattern = False
        sess_options.enable_cpu_mem_arena = False
        sess_options.log_severity_level = 3

        if "CUDAExecutionProvider" not in [p[0] if isinstance(p, tuple) else p for p in providers]:
            if self._cpu_threads > 0:
                sess_options.intra_op_num_threads = self._cpu_threads
            sess_options.inter_op_num_threads = 1
            sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

        _stderr_log = os.path.join(os.path.dirname(onnx_file), "load_stderr.log")
        _saved_fd2 = None
        try:
            try:
                _saved_fd2 = os.dup(2)
                _redir_fd = os.open(_stderr_log, os.O_WRONLY | os.O_CREAT | os.O_APPEND)
                os.dup2(_redir_fd, 2)
                os.close(_redir_fd)
            except Exception:
                _saved_fd2 = None
            _tr("InferenceSession start")
            self._session = ort.InferenceSession(onnx_file, sess_options=sess_options, providers=providers)
            _tr("InferenceSession done")
        finally:
            if _saved_fd2 is not None:
                try:
                    os.dup2(_saved_fd2, 2)
                    os.close(_saved_fd2)
                except Exception:
                    pass

        input_names = {i.name for i in self._session.get_inputs()}
        self._needs_token_type_ids = "token_type_ids" in input_names

        outputs = self._session.get_outputs()
        self._output_name = outputs[0].name

        actual = self._session.get_providers()
        logger.info(
            f"OnnxReranker ready: model={self._model_name}, "
            f"variant={self._variant or 'unknown'}, "
            f"providers={actual}, output='{self._output_name}', "
            f"max_length={self._max_length}, "
            f"intra_op_threads={sess_options.intra_op_num_threads}"
        )

        import gc as _gc

        _gc.collect()

    def rerank(self, query: str, documents: list[dict[str, Any]], top_k: int = 5) -> list[dict[str, Any]]:
        import numpy as np

        self._load()

        if not documents:
            return []

        passages = [_build_rerank_passage(query, str(doc.get("title", "")), str(doc.get("text", ""))) for doc in documents]
        pairs = [(query, p) for p in passages]

        encs = self._tokenizer.encode_batch(pairs)
        input_ids = np.array([e.ids for e in encs], dtype=np.int64)
        attention_mask = np.array([e.attention_mask for e in encs], dtype=np.int64)
        feed = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if self._needs_token_type_ids:
            feed["token_type_ids"] = np.zeros_like(input_ids, dtype=np.int64)

        outputs = self._session.run([self._output_name], feed)
        logits = outputs[0]

        if logits.ndim == 2:
            if logits.shape[1] == 1:
                scores = logits[:, 0]
            else:
                scores = logits[:, -1]
        else:
            scores = logits.ravel()

        for i, doc in enumerate(documents):
            doc["rerank_score"] = _sigmoid_prob(float(scores[i]))

        reranked = sorted(documents, key=lambda d: d["rerank_score"], reverse=True)
        return reranked[:top_k]

    def score_texts(self, query: str, texts: list[str]) -> list[float]:
        """Score raw passages on a ``[0.0, 1.0]`` sigmoid probability scale."""
        import numpy as np

        self._load()
        if not texts:
            return []

        pairs = [(query, _build_rerank_passage(query, "", text)) for text in texts]
        encs = self._tokenizer.encode_batch(pairs)
        input_ids = np.array([e.ids for e in encs], dtype=np.int64)
        attention_mask = np.array([e.attention_mask for e in encs], dtype=np.int64)
        feed = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if self._needs_token_type_ids:
            feed["token_type_ids"] = np.zeros_like(input_ids, dtype=np.int64)

        outputs = self._session.run([self._output_name], feed)
        logits = outputs[0]
        if logits.ndim == 2:
            raw_scores = logits[:, 0] if logits.shape[1] == 1 else logits[:, -1]
        else:
            raw_scores = logits.ravel()
        return [_sigmoid_prob(float(score)) for score in raw_scores]

    @property
    def model_name(self) -> str:
        if self._variant:
            return f"{self._model_name} ({self._variant})"
        return self._model_name

    def is_loaded(self) -> bool:
        return self._session is not None

    def unload(self) -> None:
        import gc

        if self._session is None:
            return
        logger.info(f"Unloading OnnxReranker ({self._model_name})...")
        self._session = None
        self._tokenizer = None
        self._output_name = None
        self._variant = None
        gc.collect()


class NoReranker(Reranker):
    """Pass-through: no reranking, return as-is."""

    def rerank(self, query: str, documents: list[dict[str, Any]], top_k: int = 5) -> list[dict[str, Any]]:
        return documents[:top_k]

    def score_texts(self, query: str, texts: list[str]) -> list[float]:
        raise RuntimeError("reranker disabled")

    @property
    def model_name(self) -> str:
        return "none"


def create_reranker(config: dict) -> Reranker:
    """
    Factory: create reranker from config dict.

    Supports "auto" / "local":
    - If PyTorch (`torch` + `sentence-transformers`) is installed in the venv,
      loads `LocalReranker` (`BAAI/bge-reranker-v2-m3` on Apple Metal `mps` in FP16).
    - Otherwise seamlessly falls back to `OnnxReranker` (`jinaai/jina-reranker-v2-base-multilingual`
      in full-precision `FP32` / `FP16` across 8 AMX threads).
    """
    mode = str(config.get("mode", "none")).lower()

    if mode in ("auto", "local"):
        if _has_torch_st():
            logger.info("Initializing LocalReranker (PyTorch MPS/CUDA native BGE-Reranker-v2-M3)")
            return LocalReranker(
                model_name=config.get("model", "BAAI/bge-reranker-v2-m3"),
                cache_dir=config.get("hf_cache_dir") or config.get("cache_dir"),
                device=config.get("device", "mps"),
                max_length=int(config.get("max_length", 512)),
                batch_size=int(config.get("batch_size", 32)),
            )
        onnx_model = config.get("onnx_model", "jinaai/jina-reranker-v2-base-multilingual")
        # Delegate None to OnnxReranker.__init__ so cache_dir resolution matches mode="onnx"
        # while preserving any explicit config["cache_dir"] untouched.
        onnx_cache = config.get("cache_dir")
        logger.info(
            "PyTorch not found in venv; using AMX full-precision OnnxReranker "
            f"(model={onnx_model}, prefer_fp32={config.get('prefer_fp32', True)}, "
            f"cpu_threads={config.get('cpu_threads', 8)})"
        )
        return OnnxReranker(
            model_name=onnx_model,
            cache_dir=onnx_cache,
            device="cpu",
            max_length=int(config.get("max_length", 512)),
            prefer_int8=bool(config.get("prefer_int8", False)),
            prefer_fp32=bool(config.get("prefer_fp32", True)),
            cpu_threads=int(config.get("cpu_threads", 8)),
        )

    if mode == "fastembed":
        return FastEmbedReranker(
            model_name=config.get("model", "jinaai/jina-reranker-v2-base-multilingual"),
            cache_dir=config.get("cache_dir"),
            device=config.get("device", "cpu"),
        )
    elif mode == "onnx":
        return OnnxReranker(
            model_name=config.get("onnx_model") or config.get("model", "jinaai/jina-reranker-v2-base-multilingual"),
            cache_dir=config.get("cache_dir"),
            device=config.get("device", "cpu"),
            max_length=int(config.get("max_length", 512)),
            gpu_mem_limit_gb=float(config.get("gpu_mem_limit_gb", 1.5)),
            prefer_int8=bool(config.get("prefer_int8", False)),
            prefer_fp32=bool(config.get("prefer_fp32", True)),
            cpu_threads=int(config.get("cpu_threads", 8)),
        )
    elif mode == "api":
        return APIReranker(
            api_url=config["url"],
            api_key=config.get("key", ""),
            model_name=config.get("model", "jina-reranker-v2-base-multilingual"),
        )
    else:
        return NoReranker()

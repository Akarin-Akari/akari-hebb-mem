"""
Embedding providers for akari-mem-mcp.

Supports 6 modes:
1. AUTO      — prefers PyTorch MPS/CUDA (BGE-M3 FP16) if torch is installed, else ONNX FP32/FP16
2. LOCAL     — sentence-transformers (BGE-M3 on Apple MPS / CUDA / CPU), best quality
3. ONNX      — onnxruntime (BGE-M3 FP32/FP16 with Apple Silicon multi-thread AMX or CUDA EP)
4. FASTEMBED — ONNX-based FastEmbed (BGE-small, etc.), lightweight
5. API       — OpenAI-compatible embedding API, zero local resources
6. DEFAULT   — ChromaDB built-in (all-MiniLM-L6-v2), fallback
"""

from __future__ import annotations

import json
import logging
import os
import threading
from abc import ABC, abstractmethod
from typing import Any

logger = logging.getLogger("akari-mem.embeddings")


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


def ensure_hf_hub_compat() -> None:
    """Restore ``huggingface_hub.utils.httpx`` when missing in huggingface-hub >= 1.16.

    ``datasets<=5.2`` (pulled in by dev/eval extras) imports ``httpx`` from
    ``huggingface_hub.utils`` during ``sentence_transformers`` import. Without
    this shim, importing ``sentence_transformers`` raises ``ImportError`` and
    silently degrades local PyTorch MPS/CUDA embedding/reranking.
    """
    try:
        import httpx
        import huggingface_hub.utils as hf_utils

        if not hasattr(hf_utils, "httpx"):
            hf_utils.httpx = httpx  # type: ignore[attr-defined]
    except ImportError:
        pass


def _has_torch_st() -> bool:
    """Return True if both torch and sentence_transformers are importable."""
    ensure_hf_hub_compat()
    try:
        import sentence_transformers  # noqa: F401
        import torch  # noqa: F401

        return True
    except ImportError:
        return False


def _resolve_hf_snapshot(model_name: str, cache_dir: str | None) -> str:
    """
    Resolve a HuggingFace Hub cache directory (`models--ORG--NAME/snapshots/<hash>`)
    to its concrete local snapshot path so offline loading works instantaneously.
    """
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


class EmbeddingProvider(ABC):
    """Abstract base for embedding providers."""

    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for a list of texts."""
        ...

    @property
    @abstractmethod
    def dimension(self) -> int: ...

    @property
    @abstractmethod
    def model_name(self) -> str: ...


class LocalEmbeddingProvider(EmbeddingProvider):
    """
    Local embedding via sentence-transformers (PyTorch native).
    Supports Apple Silicon Metal (MPS FP16), NVIDIA CUDA (BF16/FP16), and CPU.
    Includes thread-safe locking for macOS Metal MPS command buffers and idle-unload.
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-m3",
        cache_dir: str | None = None,
        device: str | None = None,
        max_length: int = 512,
        batch_size: int = 32,
    ):
        self._model_name = model_name
        self._cache_dir = cache_dir or _default_hf_cache_dir()
        self._device = device  # None or "auto" = auto-detect (cuda > mps > cpu)
        self._max_length = int(max_length)
        self._batch_size = int(batch_size)
        self._model = None
        self._dim: int | None = 1024 if "bge-m3" in model_name.lower() else None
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
        if requested in ("cpu",):
            return "cpu"

        # Auto-detect fallback
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def _resolve_dtype(self, device: str):
        """Pick optimal dtype for the device: MPS -> FP16, CUDA -> BF16/FP16, CPU -> FP32."""
        try:
            import torch

            if device == "mps":
                logger.info("Using FP16 on Apple Silicon Metal (MPS native)")
                return torch.float16
            if device == "cuda":
                if torch.cuda.is_bf16_supported():
                    logger.info("Using BF16 (Blackwell/Ampere native)")
                    return torch.bfloat16
                logger.info("BF16 not supported, falling back to FP16")
                return torch.float16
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
                f"Loading local embedding model: {self._model_name} "
                f"(path={resolved_path}) on device={device}, dtype={dtype_name} ..."
            )
            ensure_hf_hub_compat()
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError:
                raise RuntimeError(
                    "sentence-transformers not installed. Run: uv pip install torch sentence-transformers"
                )
            try:
                import torch

                torch.set_num_threads(8)
            except Exception:
                pass
            model_kwargs = {}
            if dtype is not None:
                model_kwargs["torch_dtype"] = dtype
            st_kwargs: dict = {"device": device, "model_kwargs": model_kwargs}
            if not os.path.isdir(resolved_path):
                st_kwargs["cache_folder"] = self._cache_dir
            self._model = SentenceTransformer(resolved_path, **st_kwargs)
            if self._max_length > 0:
                self._model.max_seq_length = self._max_length
            if hasattr(self._model, "get_embedding_dimension"):
                self._dim = self._model.get_embedding_dimension()
            else:
                self._dim = self._model.get_sentence_embedding_dimension()
            logger.info(
                f"LocalEmbeddingProvider ready: dim={self._dim}, device={device}, "
                f"dtype={dtype_name}, max_seq_length={self._model.max_seq_length}"
            )

    def embed(self, texts: list[str]) -> list[list[float]]:
        self._load()
        with self._lock:
            embeddings = self._model.encode(
                texts,
                batch_size=self._batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
        return embeddings.tolist()

    @property
    def dimension(self) -> int:
        if self._dim is None:
            self._load()
        return self._dim  # type: ignore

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
            logger.info(f"Unloading LocalEmbeddingProvider ({self._model_name}) to free Unified Memory/VRAM...")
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


class APIEmbeddingProvider(EmbeddingProvider):
    """
    Online embedding via OpenAI-compatible API.
    Works with: OpenAI, Azure OpenAI, Ollama, LiteLLM, vLLM, etc.
    """

    def __init__(
        self,
        api_url: str,
        api_key: str,
        model_name: str = "text-embedding-3-small",
        dimension: int = 1536,
    ):
        self._api_url = api_url.rstrip("/")
        self._api_key = api_key
        self._model_name = model_name
        self._dimension = dimension

    def embed(self, texts: list[str]) -> list[list[float]]:
        import urllib.request

        payload = json.dumps(
            {
                "model": self._model_name,
                "input": texts,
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

        sorted_data = sorted(result["data"], key=lambda d: d["index"])
        return [d["embedding"] for d in sorted_data]

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def model_name(self) -> str:
        return self._model_name


class DefaultEmbeddingProvider(EmbeddingProvider):
    """ChromaDB built-in (all-MiniLM-L6-v2). Zero-config fallback."""

    def __init__(self):
        self._fn = None
        self._dim = 384

    def _load(self):
        if self._fn is None:
            try:
                from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

                self._fn = DefaultEmbeddingFunction()
            except ImportError:
                from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

                self._fn = ONNXMiniLM_L6_V2()

    def embed(self, texts: list[str]) -> list[list[float]]:
        self._load()
        raw = self._fn(texts)
        results = []
        for vec in raw:
            if hasattr(vec, "tolist"):
                vec = vec.tolist()
            results.append(vec)
        return results

    @property
    def dimension(self) -> int:
        return self._dim

    @property
    def model_name(self) -> str:
        return "all-MiniLM-L6-v2"


class OnnxEmbeddingProvider(EmbeddingProvider):
    """
    ONNX-based embedding via onnxruntime (CUDA EP / Apple Silicon AMX CPU EP).

    Expected layout under `model_path`:
        <model_path>/onnx/model.onnx              (graph)
        <model_path>/onnx/model.onnx_data         (external weights)
        <model_path>/onnx/tokenizer.json
    """

    def __init__(
        self,
        model_path: str | None = None,
        model_name: str = "BAAI/bge-m3",
        device: str = "cpu",
        max_length: int = 512,
        normalize: bool = True,
        pooling: str = "cls",
        prefer_trt: bool = False,
        trt_workspace_mb: int = 1024,
        gpu_mem_limit_gb: float = 3.0,
        cpu_threads: int = 8,
    ):
        self._model_path = model_path or os.path.join(_default_hf_cache_dir(), "bge-m3-onnx-fp32")
        self._model_name = model_name
        self._device = (device or "cpu").lower()
        self._max_length = int(max_length)
        self._normalize = normalize
        self._pooling = pooling  # "cls" | "mean"
        self._prefer_trt = bool(prefer_trt)
        self._trt_workspace_mb = int(trt_workspace_mb)
        self._gpu_mem_limit_bytes = int(gpu_mem_limit_gb * 1024 * 1024 * 1024)
        self._cpu_threads = int(cpu_threads)
        self._session = None
        self._tokenizer = None
        self._dim: int | None = 1024 if "bge-m3" in model_name.lower() else None
        self._output_name: str | None = None
        self._needs_token_type_ids: bool = False

    def _load(self):
        if self._session is not None:
            return

        def _tr(msg: str) -> None:
            try:
                import os as _os
                import time as _t

                _p = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "data", "warmup.log")
                with open(_p, "a", encoding="utf-8") as _f:
                    _f.write(f"[{_t.strftime('%H:%M:%S')}] [onnx-load] {msg}\n")
                    _f.flush()
            except Exception:
                pass

        _tr("import onnxruntime")
        import onnxruntime as ort

        ort.set_default_logger_severity(3)  # 0=Verbose,1=Info,2=Warn,3=Err,4=Fatal

        onnx_dir = os.path.join(self._model_path, "onnx")
        onnx_file = os.path.join(onnx_dir, "model.onnx")
        if not os.path.exists(onnx_file):
            raise FileNotFoundError(f"ONNX model file not found: {onnx_file}. Did you check model_path in config.json?")

        tokenizer_json = os.path.join(onnx_dir, "tokenizer.json")
        if not os.path.exists(tokenizer_json):
            raise FileNotFoundError(
                f"tokenizer.json not found at {tokenizer_json}. This file is required for the fast Rust tokenizer."
            )
        _tr(f"Tokenizer.from_file start (path={tokenizer_json})")
        from tokenizers import Tokenizer as _FastTok

        self._tokenizer = _FastTok.from_file(tokenizer_json)
        self._tokenizer.enable_padding(pad_id=1, pad_token="<pad>")
        self._tokenizer.enable_truncation(max_length=self._max_length)
        _tr("Tokenizer.from_file done")

        providers: list = []
        avail_providers = set(ort.get_available_providers())
        if self._device == "cuda" and "CUDAExecutionProvider" in avail_providers:
            if self._prefer_trt and "TensorrtExecutionProvider" in avail_providers:
                trt_cache_dir = os.path.join(self._model_path, "trt_cache")
                os.makedirs(trt_cache_dir, exist_ok=True)
                trt_min = "input_ids:1x1,attention_mask:1x1,token_type_ids:1x1"
                trt_opt = "input_ids:1x64,attention_mask:1x64,token_type_ids:1x64"
                trt_max = (
                    f"input_ids:8x{self._max_length},"
                    f"attention_mask:8x{self._max_length},"
                    f"token_type_ids:8x{self._max_length}"
                )
                providers.append(
                    (
                        "TensorrtExecutionProvider",
                        {
                            "device_id": 0,
                            "trt_fp16_enable": True,
                            "trt_engine_cache_enable": True,
                            "trt_engine_cache_path": trt_cache_dir,
                            "trt_max_workspace_size": self._trt_workspace_mb * 1024 * 1024,
                            "trt_profile_min_shapes": trt_min,
                            "trt_profile_opt_shapes": trt_opt,
                            "trt_profile_max_shapes": trt_max,
                            "trt_force_sequential_engine_build": True,
                        },
                    )
                )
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

        # Apple Silicon / multi-core CPU tuning: bind intra-op threads to physical cores (8)
        if "CUDAExecutionProvider" not in [p[0] if isinstance(p, tuple) else p for p in providers]:
            if self._cpu_threads > 0:
                sess_options.intra_op_num_threads = self._cpu_threads
            sess_options.inter_op_num_threads = 1
            sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

        logger.info(
            f"Loading ONNX model: {onnx_file} "
            f"(providers={[p[0] if isinstance(p, tuple) else p for p in providers]}, "
            f"cpu_threads={self._cpu_threads}, max_length={self._max_length})"
        )
        _stderr_log = os.path.join(self._model_path, "load_stderr.log")
        _saved_fd2 = None
        try:
            try:
                _saved_fd2 = os.dup(2)
                _redir_fd = os.open(_stderr_log, os.O_WRONLY | os.O_CREAT | os.O_APPEND)
                os.dup2(_redir_fd, 2)
                os.close(_redir_fd)
            except Exception:
                _saved_fd2 = None
            _tr("ort.InferenceSession start")
            self._session = ort.InferenceSession(onnx_file, sess_options=sess_options, providers=providers)
            _tr("ort.InferenceSession done")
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
        if not outputs:
            raise RuntimeError(f"ONNX model '{onnx_file}' exposes no outputs")

        def _resolve_output_dim(shape: Any) -> int:
            shape_last = shape[-1] if shape else None
            if isinstance(shape_last, int) and not isinstance(shape_last, bool) and shape_last > 0:
                return shape_last
            return self._dim or 1024

        preferred_names = ("sentence_embedding", "pooler_output", "dense_vecs")
        for o in outputs:
            if o.name in preferred_names:
                self._output_name = o.name
                self._dim = _resolve_output_dim(o.shape)
                break
        if self._output_name is None:
            for o in outputs:
                if o.shape and len(o.shape) == 2 and isinstance(o.shape[-1], int) and o.shape[-1] == 1024:
                    self._output_name = o.name
                    self._dim = 1024
                    break
        if self._output_name is None:
            self._output_name = outputs[0].name
            self._dim = _resolve_output_dim(outputs[0].shape)

        actual = self._session.get_providers()
        logger.info(
            f"ONNX session ready: dim={self._dim}, output='{self._output_name}', "
            f"providers={actual}, cpu_threads={self._cpu_threads}, max_length={self._max_length}"
        )

        import gc as _gc

        _gc.collect()

    def embed(self, texts: list[str]) -> list[list[float]]:
        import numpy as np

        self._load()

        encs = self._tokenizer.encode_batch(list(texts))
        input_ids = np.array([e.ids for e in encs], dtype=np.int64)
        attention_mask = np.array([e.attention_mask for e in encs], dtype=np.int64)
        feed = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if self._needs_token_type_ids:
            feed["token_type_ids"] = np.zeros_like(input_ids, dtype=np.int64)

        outputs = self._session.run([self._output_name], feed)
        emb = outputs[0]

        if emb.ndim == 3:
            if self._pooling == "mean":
                mask = feed["attention_mask"][..., None].astype("float32")
                emb = (emb * mask).sum(axis=1) / np.clip(mask.sum(axis=1), 1e-9, None)
            else:
                emb = emb[:, 0, :]

        emb = emb.astype("float32")
        if self._normalize:
            norms = np.linalg.norm(emb, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            emb = emb / norms

        return emb.tolist()

    @property
    def dimension(self) -> int:
        if self._dim is None:
            self._load()
        return self._dim  # type: ignore

    @property
    def model_name(self) -> str:
        return self._model_name

    def is_loaded(self) -> bool:
        return self._session is not None

    def unload(self) -> None:
        import gc

        if self._session is None:
            return
        logger.info(f"Unloading ONNX session (model={self._model_name}) to free memory...")
        self._session = None
        self._tokenizer = None
        self._output_name = None
        gc.collect()


class FastEmbedProvider(EmbeddingProvider):
    """
    Lightweight ONNX-based embedding via FastEmbed (by Qdrant).
    """

    _KNOWN_DIMS = {
        "BAAI/bge-small-zh-v1.5": 512,
        "jinaai/jina-embeddings-v2-base-zh": 768,
        "BAAI/bge-small-en-v1.5": 384,
        "BAAI/bge-base-en-v1.5": 768,
        "BAAI/bge-large-en-v1.5": 1024,
        "sentence-transformers/all-MiniLM-L6-v2": 384,
    }

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-zh-v1.5",
        cache_dir: str | None = None,
    ):
        self._model_name = model_name
        self._cache_dir = cache_dir or _default_hf_cache_dir()
        self._model = None
        self._dim = self._KNOWN_DIMS.get(model_name)

    def _load(self):
        if self._model is None:
            logger.info(f"Loading FastEmbed model: {self._model_name} ...")
            try:
                from fastembed import TextEmbedding
            except ImportError:
                raise RuntimeError("fastembed not installed. Run: pip install fastembed")
            self._model = TextEmbedding(
                model_name=self._model_name,
                cache_dir=self._cache_dir,
            )
            if self._dim is None:
                probe = list(self._model.embed(["dim probe"]))
                self._dim = len(probe[0])
            logger.info(f"FastEmbed model loaded: {self._model_name} (dim={self._dim})")

    def embed(self, texts: list[str]) -> list[list[float]]:
        self._load()
        return [vec.tolist() for vec in self._model.embed(texts)]

    @property
    def dimension(self) -> int:
        if self._dim is None:
            self._load()
        return self._dim  # type: ignore

    @property
    def model_name(self) -> str:
        return self._model_name


class ChromaEmbeddingAdapter:
    """
    Adapter that wraps EmbeddingProvider into ChromaDB's EmbeddingFunction
    protocol. Supports both v0.x (__call__) and v1.x (embed_query/embed_documents).
    """

    def __init__(self, provider: EmbeddingProvider):
        self.provider = provider

    def __call__(self, input: list[str]) -> list[list[float]]:
        vecs = self.provider.embed(input)
        return [v.tolist() if hasattr(v, "tolist") else v for v in vecs]

    def embed_documents(self, documents: list[str]) -> list[list[float]]:
        vecs = self.provider.embed(documents)
        return [v.tolist() if hasattr(v, "tolist") else v for v in vecs]

    def embed_query(self, input: str) -> list[float]:
        vec = self.provider.embed([input])[0]
        return vec.tolist() if hasattr(vec, "tolist") else vec

    def name(self) -> str:
        return f"akari_mem_{self.provider.model_name}"


def create_provider(config: dict) -> EmbeddingProvider:
    """
    Factory: create embedding provider from config dict.

    Supports "auto" / "local" with automatic fallback to 8-thread AMX ONNX
    if PyTorch (`torch` + `sentence-transformers`) is not yet installed in the venv.
    """
    mode = str(config.get("mode", "default")).lower()

    if mode in ("auto", "local"):
        if _has_torch_st():
            logger.info("Initializing LocalEmbeddingProvider (PyTorch MPS/CUDA native)")
            return LocalEmbeddingProvider(
                model_name=config.get("model", "BAAI/bge-m3"),
                cache_dir=config.get("hf_cache_dir") or config.get("cache_dir"),
                device=config.get("device", "mps"),
                max_length=int(config.get("max_length", 512)),
                batch_size=int(config.get("batch_size", 32)),
            )
        model_path = config.get("model_path") or os.path.join(_default_hf_cache_dir(), "bge-m3-onnx-fp32")
        if os.path.exists(os.path.join(model_path, "onnx", "model.onnx")):
            logger.info(
                "PyTorch not found in venv; using AMX-accelerated OnnxEmbeddingProvider "
                f"(model_path={model_path}, cpu_threads={config.get('cpu_threads', 8)})"
            )
            return OnnxEmbeddingProvider(
                model_path=model_path,
                model_name=config.get("model", "BAAI/bge-m3"),
                device="cpu",
                max_length=int(config.get("max_length", 512)),
                normalize=bool(config.get("normalize", True)),
                pooling=config.get("pooling", "cls"),
                prefer_trt=False,
                cpu_threads=int(config.get("cpu_threads", 8)),
            )

    if mode == "onnx":
        return OnnxEmbeddingProvider(
            model_path=config.get("model_path") or os.path.join(_default_hf_cache_dir(), "bge-m3-onnx-fp32"),
            model_name=config.get("model", "BAAI/bge-m3"),
            device=config.get("device", "cpu"),
            max_length=int(config.get("max_length", 512)),
            normalize=bool(config.get("normalize", True)),
            pooling=config.get("pooling", "cls"),
            prefer_trt=bool(config.get("prefer_trt", False)),
            trt_workspace_mb=int(config.get("trt_workspace_mb", 1024)),
            gpu_mem_limit_gb=float(config.get("gpu_mem_limit_gb", 3.0)),
            cpu_threads=int(config.get("cpu_threads", 8)),
        )
    elif mode == "fastembed":
        return FastEmbedProvider(
            model_name=config.get("model", "BAAI/bge-small-zh-v1.5"),
            cache_dir=config.get("cache_dir"),
        )
    elif mode == "api":
        return APIEmbeddingProvider(
            api_url=config["url"],
            api_key=config.get("key", ""),
            model_name=config.get("model", "text-embedding-3-small"),
            dimension=config.get("dim", 1536),
        )
    else:
        return DefaultEmbeddingProvider()

from __future__ import annotations

import gc
import logging
import os
import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import psutil
import torch
import torch.nn.functional as F
from torch import Tensor
from tqdm.auto import tqdm
from transformers import AutoModel, AutoTokenizer

from src.compliance.model_validator import (
    ModelCompliance,
    validate_loaded_model,
    validate_model_name,
)
from src.compliance.network_guard import block_network
from src.embeddings.embedding_cache import (
    CacheIdentity,
    EmbeddingCache,
)

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class EmbedderConfig:
    model_name: str
    parameter_limit: int
    license: str
    source: str
    cache_dir: str | None
    local_files_only: bool
    offline_after_download: bool
    trust_remote_code: bool
    device: str
    dtype: str
    batch_size: int
    min_batch_size: int
    max_length: int
    fulltext_max_length: int
    normalize_embeddings: bool
    embedding_dimension: int
    progress_bar: bool
    resume: bool
    output_dtype: str
    revision: str | None = None


@dataclass(frozen=True, slots=True)
class EncodingStats:
    row_count: int
    elapsed_seconds: float
    rows_per_second: float
    peak_rss_bytes: int
    final_batch_size: int
    device: str
    dtype: str


class LocalDenseEmbedder:
    """Fully local Qwen embedding inference using the official pooling recipe."""

    def __init__(self, config: EmbedderConfig) -> None:
        validate_model_name(config.model_name)
        self.config = config
        self.tokenizer: Any | None = None
        self.model: Any | None = None
        self.device = self._resolve_device(config.device)
        self.torch_dtype = self._resolve_dtype(config.dtype, self.device)
        self.compliance: ModelCompliance | None = None
        self.model_revision: str | None = None

    def load(self) -> None:
        if self.model is not None:
            return
        validate_model_name(self.config.model_name)
        self._disable_broken_optional_torchvision()
        load_kwargs: dict[str, Any] = {
            "cache_dir": self.config.cache_dir,
            "local_files_only": self.config.local_files_only,
            "trust_remote_code": self.config.trust_remote_code,
            "revision": self.config.revision,
        }
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config.model_name,
            padding_side="left",
            **load_kwargs,
        )
        self.model = AutoModel.from_pretrained(
            self.config.model_name,
            torch_dtype=self.torch_dtype,
            **load_kwargs,
        )
        self.model.eval()
        self.model.to(self.device)
        self.model_revision = getattr(self.model.config, "_commit_hash", None)
        self.compliance = validate_loaded_model(
            self.model,
            model_name=self.config.model_name,
            parameter_limit=self.config.parameter_limit,
            model_revision=self.model_revision,
            license_name=self.config.license,
            source=self.config.source,
        )

    def validate_compliance(self) -> ModelCompliance:
        self.load()
        assert self.compliance is not None
        return self.compliance

    def encode_queries(
        self,
        texts: list[str],
        *,
        instruction: str | None = None,
        cache: EmbeddingCache | None = None,
        max_length: int | None = None,
    ) -> np.ndarray:
        formatted = [
            self.format_query(text, instruction) if instruction else str(text)
            for text in texts
        ]
        return self._encode(
            formatted,
            cache=cache,
            max_length=max_length or self.config.max_length,
            instruction=instruction,
        )[0]

    def encode_documents(
        self,
        texts: list[str],
        *,
        cache: EmbeddingCache | None = None,
        max_length: int | None = None,
    ) -> np.ndarray:
        return self._encode(
            [str(text) for text in texts],
            cache=cache,
            max_length=max_length or self.config.max_length,
            instruction=None,
        )[0]

    def encode_queries_with_stats(
        self,
        texts: list[str],
        *,
        instruction: str | None,
        cache: EmbeddingCache,
        max_length: int | None = None,
    ) -> tuple[np.ndarray, EncodingStats]:
        formatted = [
            self.format_query(text, instruction) if instruction else str(text)
            for text in texts
        ]
        return self._encode(
            formatted,
            cache=cache,
            max_length=max_length or self.config.max_length,
            instruction=instruction,
        )

    def encode_documents_with_stats(
        self,
        texts: list[str],
        *,
        cache: EmbeddingCache,
        max_length: int | None = None,
    ) -> tuple[np.ndarray, EncodingStats]:
        return self._encode(
            [str(text) for text in texts],
            cache=cache,
            max_length=max_length or self.config.max_length,
            instruction=None,
        )

    @staticmethod
    def format_query(query: str, instruction: str) -> str:
        return f"Instruct: {instruction}\nQuery:{query}"

    @staticmethod
    def last_token_pool(
        last_hidden_states: Tensor,
        attention_mask: Tensor,
    ) -> Tensor:
        left_padding = bool(
            attention_mask[:, -1].sum().item() == attention_mask.shape[0]
        )
        if left_padding:
            return last_hidden_states[:, -1]
        sequence_lengths = attention_mask.sum(dim=1) - 1
        batch_size = last_hidden_states.shape[0]
        return last_hidden_states[
            torch.arange(batch_size, device=last_hidden_states.device),
            sequence_lengths,
        ]

    def _encode(
        self,
        texts: Sequence[str],
        *,
        cache: EmbeddingCache | None,
        max_length: int,
        instruction: str | None,
    ) -> tuple[np.ndarray, EncodingStats]:
        self.load()
        assert self.model is not None and self.tokenizer is not None
        assert self.compliance is not None
        output_dtype = np.dtype(self.config.output_dtype)
        identity = CacheIdentity(
            model_name=self.config.model_name,
            model_revision=self.model_revision,
            embedding_dimension=self.config.embedding_dimension,
            normalize_embeddings=self.config.normalize_embeddings,
            max_length=max_length,
            text_hash=EmbeddingCache.hash_texts(texts),
            row_count=len(texts),
            instruction=instruction,
        )
        if cache is None:
            output = np.empty(
                (len(texts), self.config.embedding_dimension),
                dtype=output_dtype,
            )
            start_index = 0
            previous_elapsed = 0.0
            previous_peak_rss = 0
        else:
            output, start_index = cache.open_or_create(
                identity=identity,
                output_dtype=output_dtype,
                resume=self.config.resume,
            )
            cache_manifest = cache.read_manifest()
            previous_elapsed = float(
                cache_manifest.get("elapsed_seconds", 0.0)
            )
            previous_peak_rss = int(
                cache_manifest.get("peak_rss_bytes", 0)
            )

        batch_size = self.config.batch_size
        started = time.perf_counter()
        process = psutil.Process()
        peak_rss = max(previous_peak_rss, process.memory_info().rss)
        progress = tqdm(
            total=len(texts),
            initial=start_index,
            disable=not self.config.progress_bar,
            desc="Encoding",
        )
        index = start_index
        guard = block_network() if self.config.offline_after_download else nullcontext()
        with guard:
            while index < len(texts):
                current_batch_size = min(batch_size, len(texts) - index)
                batch_texts = texts[index : index + current_batch_size]
                try:
                    embeddings = self._encode_batch(batch_texts, max_length)
                except (RuntimeError, MemoryError) as error:
                    if not self._is_oom(error) or batch_size <= self.config.min_batch_size:
                        raise
                    batch_size = max(
                        self.config.min_batch_size,
                        batch_size // 2,
                    )
                    LOGGER.warning(
                        "Out of memory at batch size %d; retrying with %d",
                        current_batch_size,
                        batch_size,
                    )
                    self._clear_device_cache()
                    continue
                output[index : index + current_batch_size] = embeddings.astype(
                    output_dtype,
                    copy=False,
                )
                index += current_batch_size
                if isinstance(output, np.memmap):
                    output.flush()
                peak_rss = max(peak_rss, process.memory_info().rss)
                if cache is not None:
                    cache.mark_progress(
                        identity,
                        output_dtype,
                        next_index=index,
                        elapsed_seconds=(
                            previous_elapsed
                            + time.perf_counter()
                            - started
                        ),
                        peak_rss_bytes=peak_rss,
                    )
                progress.update(current_batch_size)
        progress.close()
        elapsed = previous_elapsed + time.perf_counter() - started
        stats = EncodingStats(
            row_count=len(texts),
            elapsed_seconds=elapsed,
            rows_per_second=len(texts) / elapsed if elapsed else 0.0,
            peak_rss_bytes=peak_rss,
            final_batch_size=batch_size,
            device=str(self.device),
            dtype=str(self.torch_dtype).replace("torch.", ""),
        )
        return np.asarray(output), stats

    def _encode_batch(
        self,
        texts: Sequence[str],
        max_length: int,
    ) -> np.ndarray:
        assert self.model is not None and self.tokenizer is not None
        batch = self.tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        batch = {name: value.to(self.device) for name, value in batch.items()}
        with torch.inference_mode():
            outputs = self.model(**batch)
            embeddings = self.last_token_pool(
                outputs.last_hidden_state,
                batch["attention_mask"],
            )
            if self.config.normalize_embeddings:
                embeddings = F.normalize(embeddings, p=2, dim=1)
        result = embeddings.float().cpu().numpy()
        if self.config.normalize_embeddings:
            norms = np.linalg.vector_norm(result, axis=1, keepdims=True)
            result = np.divide(
                result,
                norms,
                out=np.zeros_like(result, dtype=np.float32),
                where=norms > 0,
            )
        return result

    @staticmethod
    def _resolve_device(value: str) -> torch.device:
        if value != "auto":
            requested = torch.device(value)
            if requested.type == "cuda" and not torch.cuda.is_available():
                return torch.device("cpu")
            if requested.type == "mps" and not torch.backends.mps.is_available():
                return torch.device("cpu")
            return requested
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    @staticmethod
    def _resolve_dtype(value: str, device: torch.device) -> torch.dtype:
        mapping = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }
        if value not in mapping:
            raise ValueError(f"Unsupported dtype: {value}")
        dtype = mapping[value]
        if device.type == "cpu" and dtype == torch.float16:
            LOGGER.warning("float16 CPU inference is unsafe; using float32")
            return torch.float32
        return dtype

    @staticmethod
    def _is_oom(error: BaseException) -> bool:
        message = str(error).lower()
        return isinstance(error, MemoryError) or any(
            marker in message
            for marker in ("out of memory", "cannot allocate memory", "mps backend out of memory")
        )

    @staticmethod
    def _clear_device_cache() -> None:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

    @staticmethod
    def _disable_broken_optional_torchvision() -> None:
        """Keep a broken optional vision install from blocking a text model."""
        try:
            import torchvision  # noqa: F401
        except Exception:
            import transformers.utils as transformer_utils
            import transformers.utils.import_utils as import_utils

            LOGGER.warning(
                "Ignoring incompatible optional torchvision installation; "
                "Qwen text embedding inference does not use it."
            )
            import_utils.is_torchvision_available = lambda: False
            transformer_utils.is_torchvision_available = lambda: False

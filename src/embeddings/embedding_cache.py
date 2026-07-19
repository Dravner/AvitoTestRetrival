from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np


class EmbeddingCacheError(RuntimeError):
    """Raised when an embedding cache does not match the current model/input."""


@dataclass(frozen=True, slots=True)
class CacheIdentity:
    model_name: str
    model_revision: str | None
    embedding_dimension: int
    normalize_embeddings: bool
    max_length: int
    text_hash: str
    row_count: int
    instruction: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "model_revision": self.model_revision,
            "embedding_dimension": self.embedding_dimension,
            "normalize_embeddings": self.normalize_embeddings,
            "max_length": self.max_length,
            "text_hash": self.text_hash,
            "row_count": self.row_count,
            "instruction": self.instruction,
        }


class EmbeddingCache:
    """Resume-safe local `.npy` embedding cache with strict identity checks."""

    def __init__(
        self,
        embeddings_path: str | Path,
        manifest_path: str | Path | None = None,
    ) -> None:
        self.embeddings_path = Path(embeddings_path)
        self.manifest_path = (
            Path(manifest_path)
            if manifest_path is not None
            else self.embeddings_path.with_suffix(".manifest.json")
        )

    @staticmethod
    def hash_texts(texts: Sequence[str]) -> str:
        digest = hashlib.sha256()
        for text in texts:
            encoded = str(text).encode("utf-8")
            digest.update(len(encoded).to_bytes(8, "little"))
            digest.update(encoded)
        return digest.hexdigest()

    def open_or_create(
        self,
        *,
        identity: CacheIdentity,
        output_dtype: np.dtype[Any],
        resume: bool,
    ) -> tuple[np.memmap, int]:
        self.embeddings_path.parent.mkdir(parents=True, exist_ok=True)
        if self.manifest_path.exists() or self.embeddings_path.exists():
            if not (self.manifest_path.exists() and self.embeddings_path.exists()):
                raise EmbeddingCacheError(
                    f"Incomplete cache pair: {self.embeddings_path}"
                )
            manifest = self.read_manifest()
            self._validate_manifest(manifest, identity, output_dtype)
            array = np.load(self.embeddings_path, mmap_mode="r+")
            next_index = int(manifest.get("next_index", 0))
            if next_index < identity.row_count and not resume:
                raise EmbeddingCacheError(
                    "Embedding cache is incomplete and resume is disabled."
                )
            return array, next_index

        array = np.lib.format.open_memmap(
            self.embeddings_path,
            mode="w+",
            dtype=output_dtype,
            shape=(identity.row_count, identity.embedding_dimension),
        )
        self.write_manifest(identity, output_dtype, next_index=0, complete=False)
        return array, 0

    def mark_progress(
        self,
        identity: CacheIdentity,
        output_dtype: np.dtype[Any],
        next_index: int,
        *,
        elapsed_seconds: float | None = None,
        peak_rss_bytes: int | None = None,
    ) -> None:
        self.write_manifest(
            identity,
            output_dtype,
            next_index=next_index,
            complete=next_index >= identity.row_count,
            elapsed_seconds=elapsed_seconds,
            peak_rss_bytes=peak_rss_bytes,
        )

    def read_manifest(self) -> dict[str, Any]:
        return json.loads(self.manifest_path.read_text(encoding="utf-8"))

    def write_manifest(
        self,
        identity: CacheIdentity,
        output_dtype: np.dtype[Any],
        *,
        next_index: int,
        complete: bool,
        elapsed_seconds: float | None = None,
        peak_rss_bytes: int | None = None,
    ) -> None:
        value = {
            **identity.to_dict(),
            "dtype": np.dtype(output_dtype).name,
            "shape": [identity.row_count, identity.embedding_dimension],
            "next_index": next_index,
            "complete": complete,
            "elapsed_seconds": float(elapsed_seconds or 0.0),
            "peak_rss_bytes": int(peak_rss_bytes or 0),
        }
        temporary = self.manifest_path.with_suffix(
            self.manifest_path.suffix + ".tmp"
        )
        temporary.write_text(
            json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        temporary.replace(self.manifest_path)

    def _validate_manifest(
        self,
        manifest: dict[str, Any],
        identity: CacheIdentity,
        output_dtype: np.dtype[Any],
    ) -> None:
        expected = {
            **identity.to_dict(),
            "dtype": np.dtype(output_dtype).name,
            "shape": [identity.row_count, identity.embedding_dimension],
        }
        mismatches = {
            key: (manifest.get(key), expected_value)
            for key, expected_value in expected.items()
            if manifest.get(key) != expected_value
        }
        if mismatches:
            raise EmbeddingCacheError(
                "Embedding cache identity mismatch: "
                + ", ".join(
                    f"{key}={actual!r} (expected {expected_value!r})"
                    for key, (actual, expected_value) in mismatches.items()
                )
            )

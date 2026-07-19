from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def write_metadata_parquet(
    path: str | Path,
    rows: list[dict[str, Any]],
) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    pq.write_table(pa.Table.from_pylist(rows), temporary, compression="zstd")
    temporary.replace(target)


def read_metadata_parquet(path: str | Path) -> list[dict[str, Any]]:
    return pq.read_table(path).to_pylist()


def write_json(path: str | Path, value: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(target)


def load_embedding(path: str | Path, mmap_mode: str = "r") -> np.ndarray:
    return np.load(path, mmap_mode=mmap_mode)


def embedding_is_normalized(
    embeddings: np.ndarray,
    atol: float = 1e-4,
) -> bool:
    if embeddings.size == 0:
        return True
    sample = np.asarray(embeddings[: min(128, len(embeddings))], dtype=np.float32)
    norms = np.linalg.vector_norm(sample, axis=1)
    return bool(np.allclose(norms, 1.0, atol=atol))


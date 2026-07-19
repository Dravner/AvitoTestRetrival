from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from dataclasses import asdict
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from src.embeddings.artifacts import write_json, write_metadata_parquet
from src.embeddings.config import QwenPipelineConfig
from src.embeddings.embedding_cache import EmbeddingCache
from src.embeddings.local_qwen_embedder import LocalDenseEmbedder

LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Encode the Qwen dense corpus.")
    parser.add_argument("--corpus-dir", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict[str, object]]:
    with path.open("r", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    config = QwenPipelineConfig.from_yaml(args.config)
    output_dir = Path(config.paths["embeddings_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    articles_path = args.corpus_dir / "articles_clean.jsonl"
    chunks_path = args.corpus_dir / "article_chunks.jsonl"
    articles = sorted(
        load_jsonl(articles_path),
        key=lambda row: _sortable_id(str(row["article_id"])),
    )
    chunks = sorted(
        load_jsonl(chunks_path),
        key=lambda row: str(row["chunk_id"]),
    )
    embedder = LocalDenseEmbedder(config.embedder)
    compliance = embedder.validate_compliance()
    compliance.save(config.paths["compliance_path"])

    title_texts = [str(row["title"]) for row in articles]
    fulltext_texts = [str(row["clean_text"]) for row in articles]
    chunk_texts = [str(row["text_with_context"]) for row in chunks]
    jobs = [
        (
            "title",
            title_texts,
            output_dir / "title_embeddings.npy",
            config.embedder.max_length,
        ),
        (
            "fulltext",
            fulltext_texts,
            output_dir / "fulltext_embeddings.npy",
            config.embedder.fulltext_max_length,
        ),
        (
            "chunk",
            chunk_texts,
            output_dir / "chunk_embeddings.npy",
            config.embedder.max_length,
        ),
    ]
    encoding_stats: dict[str, object] = {}
    for name, texts, path, max_length in jobs:
        LOGGER.info("Encoding %s embeddings: %d rows", name, len(texts))
        _, stats = embedder.encode_documents_with_stats(
            texts,
            cache=EmbeddingCache(path),
            max_length=max_length,
        )
        encoding_stats[name] = asdict(stats)

    title_metadata = [
        {
            "row_index": index,
            "article_id": str(row["article_id"]),
            "title": str(row["title"]),
        }
        for index, row in enumerate(articles)
    ]
    chunk_metadata = [
        {
            "row_index": index,
            "chunk_id": str(row["chunk_id"]),
            "article_id": str(row["article_id"]),
            "title": str(row["title"]),
            "breadcrumb": list(row["breadcrumb"]),
        }
        for index, row in enumerate(chunks)
    ]
    write_metadata_parquet(
        output_dir / "title_metadata.parquet",
        title_metadata,
    )
    write_metadata_parquet(
        output_dir / "chunk_metadata.parquet",
        chunk_metadata,
    )
    manifest = {
        "model": compliance.to_dict(),
        "device": str(embedder.device),
        "dtype": str(embedder.torch_dtype).replace("torch.", ""),
        "embedding_dimension": config.embedder.embedding_dimension,
        "normalize_embeddings": config.embedder.normalize_embeddings,
        "source": {
            "articles_clean_sha256": sha256(articles_path),
            "article_chunks_sha256": sha256(chunks_path),
        },
        "counts": {
            "title_embeddings": len(title_texts),
            "fulltext_embeddings": len(fulltext_texts),
            "chunk_embeddings": len(chunk_texts),
        },
        "encoding_stats": encoding_stats,
        "fulltext_is_diagnostic_truncated_representation": True,
        "primary_dense_retrieval": "chunk_embeddings",
    }
    write_json(output_dir / "manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


def _sortable_id(value: str) -> tuple[int, int | str]:
    return (0, int(value)) if value.isdigit() else (1, value)


if __name__ == "__main__":
    raise SystemExit(main())


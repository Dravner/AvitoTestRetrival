from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from src.retrieval.bm25_plus import BM25PlusRetriever, save_manifest
from src.retrieval.config import RetrievalConfig
from src.retrieval.lexical_tokenizer import LexicalTokenizer

LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build BM25/BM25+ lexical indexes.")
    parser.add_argument("--corpus-dir", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument(
        "--index-dir",
        type=Path,
        default=Path("artifacts/retrieval/bm25/index"),
    )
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
    config = RetrievalConfig.from_yaml(args.config)
    articles_path = args.corpus_dir / "articles_clean.jsonl"
    chunks_path = args.corpus_dir / "article_chunks.jsonl"
    articles = load_jsonl(articles_path)
    chunks = load_jsonl(chunks_path)
    args.index_dir.mkdir(parents=True, exist_ok=True)

    manifests: dict[str, object] = {
        "source": {
            "articles_clean_sha256": sha256(articles_path),
            "article_chunks_sha256": sha256(chunks_path),
        },
        "indexes": {},
    }
    for name in sorted(config.tokenizers):
        LOGGER.info("Building %s indexes", name)
        retriever = BM25PlusRetriever(
            LexicalTokenizer(config.tokenizers[name]),
            config.bm25,
            config.aggregation,
        )
        retriever.fit(articles, chunks)
        index_path = args.index_dir / f"{name}.pkl"
        retriever.save(index_path)
        manifest = retriever.manifest()
        manifest["file"] = index_path.name
        manifest["sha256"] = sha256(index_path)
        manifests["indexes"][name] = manifest

    save_manifest(args.index_dir / "manifest.json", manifests)
    print(json.dumps(manifests, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


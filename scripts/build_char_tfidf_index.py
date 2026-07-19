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

from src.retrieval.char_config import CharRetrievalConfig
from src.retrieval.char_tfidf import CharTfidfRetriever

LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build char TF-IDF indexes.")
    parser.add_argument("--corpus-dir", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/retrieval/char_tfidf"),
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
    config = CharRetrievalConfig.from_yaml(args.config)
    articles_path = args.corpus_dir / "articles_clean.jsonl"
    chunks_path = args.corpus_dir / "article_chunks.jsonl"
    articles = load_jsonl(articles_path)
    chunks = load_jsonl(chunks_path)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, object] = {
        "source": {
            "articles_clean_sha256": sha256(articles_path),
            "article_chunks_sha256": sha256(chunks_path),
        },
        "variants": {},
    }
    for variant in config.index_variants:
        LOGGER.info("Building char TF-IDF variant %s", variant.name)
        retriever = CharTfidfRetriever(
            variant,
            config.normalization,
            config.aggregation,
        )
        retriever.fit(articles, chunks)
        retriever.save(args.output_dir)
        metadata_path = (
            args.output_dir / "vectorizers" / f"{variant.name}.json"
        )
        manifest["variants"][variant.name] = json.loads(
            metadata_path.read_text(encoding="utf-8")
        )

    manifest_path = args.output_dir / "index_manifest.json"
    temporary = manifest_path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(manifest_path)
    print(
        json.dumps(
            {
                "source": manifest["source"],
                "variants": {
                    name: {
                        "config": value["config"],
                        "indexes": value["indexes"],
                    }
                    for name, value in manifest["variants"].items()
                },
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

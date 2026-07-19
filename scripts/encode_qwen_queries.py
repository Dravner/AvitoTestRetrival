from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from src.embeddings.artifacts import write_json
from src.embeddings.config import QwenPipelineConfig
from src.embeddings.embedding_cache import EmbeddingCache
from src.embeddings.local_qwen_embedder import LocalDenseEmbedder
from src.retrieval.evaluation import load_queries


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Encode calibration/test queries.")
    parser.add_argument("--calibration-path", required=True, type=Path)
    parser.add_argument("--test-path", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    config = QwenPipelineConfig.from_yaml(args.config)
    output_dir = Path(config.paths["embeddings_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    calibration = load_queries(args.calibration_path)
    test = load_queries(args.test_path)
    embedder = LocalDenseEmbedder(config.embedder)
    compliance = embedder.validate_compliance()
    compliance.save(config.paths["compliance_path"])
    stats: dict[str, object] = {}

    for split, records in (("calibration", calibration), ("test", test)):
        texts = [record.query_text for record in records]
        for variant in config.instructions:
            instruction = (
                variant.query_instruction
                if variant.use_query_instruction
                else None
            )
            path = output_dir / f"{split}_query_embeddings_{variant.name}.npy"
            _, encoding_stats = embedder.encode_queries_with_stats(
                texts,
                instruction=instruction,
                cache=EmbeddingCache(path),
            )
            stats[f"{split}_{variant.name}"] = asdict(encoding_stats)

    manifest_path = output_dir / "query_manifest.json"
    write_json(
        manifest_path,
        {
            "model": compliance.to_dict(),
            "counts": {
                "calibration_queries": len(calibration),
                "test_queries": len(test),
            },
            "instruction_variants": [
                {
                    "name": variant.name,
                    "use_query_instruction": variant.use_query_instruction,
                    "query_instruction": variant.query_instruction,
                }
                for variant in config.instructions
            ],
            "encoding_stats": stats,
        },
    )
    print(manifest_path.read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from src.embeddings.config import QwenPipelineConfig
from src.embeddings.local_qwen_embedder import LocalDenseEmbedder


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Load and validate the local embedding model."
    )
    parser.add_argument("--config", required=True, type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    config = QwenPipelineConfig.from_yaml(args.config)
    embedder = LocalDenseEmbedder(config.embedder)
    compliance = embedder.validate_compliance()
    compliance.save(config.paths["compliance_path"])
    print(
        json.dumps(
            {
                **compliance.to_dict(),
                "device": str(embedder.device),
                "dtype": str(embedder.torch_dtype).replace("torch.", ""),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import yaml

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from src.retrieval.candidate_pool import (
    CandidatePoolRecord,
    build_candidate_pools,
    candidate_recall,
    write_candidate_pools,
)
from src.retrieval.evaluation import QueryRecord, load_queries


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build the final multi-channel candidate pools."
    )
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    config: dict[str, Any] = yaml.safe_load(
        args.config.read_text(encoding="utf-8")
    )
    output_dir = Path(config["paths"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    calibration = load_queries(config["paths"]["calibration"])
    test = load_queries(config["paths"]["test"])
    pools = {
        "random": build_pool(
            config, calibration, split="calibration", scheme="random"
        ),
        "grouped": build_pool(
            config, calibration, split="calibration", scheme="grouped"
        ),
        "test": build_pool(
            config, test, split="test", scheme="test"
        ),
    }
    for name, values in pools.items():
        write_candidate_pools(output_dir / f"{name}.jsonl", values)
    metrics = {
        "random": pool_metrics(pools["random"]),
        "grouped": pool_metrics(pools["grouped"]),
        "test_query_count": len(pools["test"]),
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    return 0


def build_pool(
    config: dict[str, Any],
    records: list[QueryRecord],
    *,
    split: str,
    scheme: str,
) -> list[CandidatePoolRecord]:
    candidate_files = {
        name: (raw[split], int(raw["top_k"]))
        for name, raw in config["channels"].items()
    }
    suffix = (
        "test.parquet"
        if split == "test"
        else (
            "calibration_oof.parquet"
            if scheme == "random"
            else "calibration_grouped_oof.parquet"
        )
    )
    supervised = {
        "centroid": (
            f"artifacts/features/centroids/{suffix}",
            "selected_centroid_score",
            int(config["supervised_top_k"]),
        ),
        "knn": (
            f"artifacts/features/knn/{suffix}",
            "selected_knn_score",
            int(config["supervised_top_k"]),
        ),
        "label_propagation": (
            f"artifacts/features/label_propagation/{suffix}",
            "selected_lp_score",
            int(config["supervised_top_k"]),
        ),
        "supervised_final": (
            f"artifacts/features/label_propagation/{suffix}",
            "retrieval_supervised_score",
            int(config["final_supervised_top_k"]),
        ),
    }
    return build_candidate_pools(
        records,
        candidate_files=candidate_files,
        supervised_files=supervised,
        pool_size=int(config["pool_size"]),
        ensure_positives=False,
    )


def pool_metrics(values: list[CandidatePoolRecord]) -> dict[str, Any]:
    return {
        "query_count": len(values),
        "candidate_recall_at_50": candidate_recall(values, 50),
        "candidate_recall_at_100": candidate_recall(values, 100),
        "candidate_count": sum(
            len(pool.candidates) for pool in values
        ),
    }


if __name__ == "__main__":
    raise SystemExit(main())

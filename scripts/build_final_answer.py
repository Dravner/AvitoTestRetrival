from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from src.data.corpus_io import load_articles
from src.ensemble.final_blend import blend_rankings
from src.ensemble.rank_ensemble import ensemble_model_scores
from src.ensemble.submission_builder import (
    build_submission_frame,
    validate_submission_frame,
    write_submission,
)
from src.ltr.metrics import ranking_metrics
from src.retrieval.evaluation import load_queries


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build the final random/grouped fold-seed blend."
    )
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    config: dict[str, Any] = yaml.safe_load(
        args.config.read_text(encoding="utf-8")
    )
    paths = config["paths"]
    output_dir = Path(paths["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    random_oof = ensemble_model_scores(
        pq.read_table(paths["random_oof_scores"]).to_pandas(),
        method=str(config["random_method"]),
        softmax_temperature=float(config["softmax_temperature"]),
    )
    grouped_oof = ensemble_model_scores(
        pq.read_table(paths["grouped_oof_scores"]).to_pandas(),
        method=str(config["grouped_method"]),
    )
    random_test = ensemble_model_scores(
        pq.read_table(paths["random_test_scores"]).to_pandas(),
        method=str(config["random_method"]),
        softmax_temperature=float(config["softmax_temperature"]),
    )
    grouped_test = ensemble_model_scores(
        pq.read_table(paths["grouped_test_scores"]).to_pandas(),
        method=str(config["grouped_method"]),
    )
    grouped_weight = float(config["grouped_weight"])
    oof = blend_rankings(
        random_oof,
        grouped_oof,
        grouped_weight=grouped_weight,
    )
    test_predictions = blend_rankings(
        random_test,
        grouped_test,
        grouped_weight=grouped_weight,
    )
    pq.write_table(
        pa.Table.from_pandas(oof, preserve_index=False),
        output_dir / "oof_predictions.parquet",
        compression="zstd",
    )
    pq.write_table(
        pa.Table.from_pandas(
            test_predictions, preserve_index=False
        ),
        output_dir / "test_predictions.parquet",
        compression="zstd",
    )
    test = load_queries(paths["test"])
    articles = load_articles(paths["articles"])
    submission = build_submission_frame(
        test_predictions,
        [record.query_id for record in test],
        top_k=int(config["top_k"]),
    )
    validation = validate_submission_frame(
        submission,
        expected_query_ids=[record.query_id for record in test],
        valid_article_ids=articles,
        top_k=int(config["top_k"]),
        require_exact_top_k=True,
    )
    artifact_answer = output_dir / "answer.csv"
    write_submission(submission, artifact_answer)
    root_answer = Path(paths["answer"])
    shutil.copyfile(artifact_answer, root_answer)
    checksum = sha256(root_answer)
    expected_checksum = str(
        config.get("expected_sha256", "")
    ).strip()
    checksum_matches = (
        not expected_checksum or checksum == expected_checksum
    )
    if not checksum_matches:
        raise RuntimeError(
            "Reproduction checksum mismatch: "
            f"expected={expected_checksum}, actual={checksum}"
        )
    metrics = {
        "selection_protocol": (
            "Fixed rank-percentile blend selected on calibration OOF. "
            "Adaptive disagreement gating was rejected after nested CV."
        ),
        "random_method": config["random_method"],
        "grouped_method": config["grouped_method"],
        "grouped_weight": grouped_weight,
        "random_oof": ranking_metrics(random_oof, "score"),
        "grouped_oof": ranking_metrics(grouped_oof, "score"),
        "final_oof": ranking_metrics(oof, "score"),
        "rejected_adaptive_gate_nested_map_at_10": 0.7571917989417989,
        "validation": validation,
        "sha256": checksum,
        "expected_sha256": expected_checksum,
        "checksum_matches": checksum_matches,
        "answer": str(root_answer),
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    return 0


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())

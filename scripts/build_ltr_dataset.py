from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from src.features.dataset_builder import build_ltr_frame
from src.features.feature_registry import default_feature_registry
from src.retrieval.evaluation import load_queries


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build leakage-safe pairwise LTR datasets."
    )
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    config: dict[str, Any] = yaml.safe_load(
        args.config.read_text(encoding="utf-8")
    )
    output_dir = Path(config["paths"]["output_dir"])
    dataset_dir = output_dir / "datasets"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    registry = default_feature_registry()
    folds = pq.read_table(config["paths"]["folds"]).to_pandas()
    calibration = load_queries(config["paths"]["calibration"])
    test = load_queries(config["paths"]["test"])
    summaries: dict[str, Any] = {}
    leakage_audit: dict[str, Any] = {
        "passed": True,
        "fold_artifacts": {},
        "train_fold_priors": (
            "Calibration priors exclude all labels from the row's "
            "validation fold; test priors use calibration labels only."
        ),
    }
    for scheme, fold_column in (
        ("random", config["primary_fold_column"]),
        ("grouped", config["grouped_fold_column"]),
    ):
        leakage_audit["fold_artifacts"][scheme] = {}
        for source_name in ("centroids", "knn", "propagation"):
            leakage_audit["fold_artifacts"][scheme][source_name] = (
                verify_oof_fold_alignment(
                    Path(config["sources"][source_name][scheme]),
                    folds,
                    fold_column,
                )
            )
        frame = build_ltr_frame(
            records=calibration,
            pools_path=config["sources"]["candidate_pools"][scheme],
            folds=folds,
            fold_column=fold_column,
            retrieval_path=config["sources"]["retrieval"]["calibration"],
            centroid_path=config["sources"]["centroids"][scheme],
            knn_path=config["sources"]["knn"][scheme],
            propagation_path=config["sources"]["propagation"][scheme],
            articles_path=config["paths"]["articles"],
            chunks_path=config["paths"]["chunks"],
            links_path=config["paths"]["links"],
            registry=registry,
            article_count=int(config["article_count"]),
        )
        path = dataset_dir / f"calibration_{scheme}.parquet"
        pq.write_table(
            pa.Table.from_pandas(frame, preserve_index=False),
            path,
            compression="zstd",
        )
        summaries[scheme] = summarize(frame)
    test_frame = build_ltr_frame(
        records=test,
        pools_path=config["sources"]["candidate_pools"]["test"],
        folds=None,
        fold_column=None,
        retrieval_path=config["sources"]["retrieval"]["test"],
        centroid_path=config["sources"]["centroids"]["test"],
        knn_path=config["sources"]["knn"]["test"],
        propagation_path=config["sources"]["propagation"]["test"],
        articles_path=config["paths"]["articles"],
        chunks_path=config["paths"]["chunks"],
        links_path=config["paths"]["links"],
        registry=registry,
        article_count=int(config["article_count"]),
        frequency_records=calibration,
    )
    pq.write_table(
        pa.Table.from_pandas(test_frame, preserve_index=False),
        dataset_dir / "test.parquet",
        compression="zstd",
    )
    summaries["test"] = summarize(test_frame)
    registry.save(output_dir / "feature_registry.json")
    leakage_audit["oof_required_feature_count"] = sum(
        definition.requires_oof
        for definition in registry.definitions
        if definition.available
    )
    (output_dir / "leakage_audit.json").write_text(
        json.dumps(leakage_audit, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (output_dir / "dataset_stats.json").write_text(
        json.dumps(summaries, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summaries, ensure_ascii=False, indent=2))
    return 0


def summarize(frame: Any) -> dict[str, Any]:
    positives = frame[frame["label"] == 1]
    recall_at: dict[str, float] = {}
    for cutoff in (50, 100):
        values = []
        for _, group in frame.groupby("query_id", sort=False):
            relevant = int(group["label"].sum())
            if relevant:
                values.append(
                    int(
                        (
                            (group["label"] == 1)
                            & (group["candidate_rank"] <= cutoff)
                        ).sum()
                    )
                    / relevant
                )
        recall_at[f"candidate_recall_at_{cutoff}"] = (
            float(sum(values) / len(values)) if values else 0.0
        )
    return {
        "rows": len(frame),
        "queries": int(frame["query_id"].nunique()),
        "articles": int(frame["article_id"].nunique()),
        "positives": int(frame["label"].sum()),
        "positive_rows_injected_after_top100": int(
            (positives["candidate_rank"] > 100).sum()
        ),
        **recall_at,
        "features": len(frame.columns) - 5,
        "nan_count": int(frame.isna().sum().sum()),
        "min_candidates_per_query": int(
            frame.groupby("query_id").size().min()
        ),
        "max_candidates_per_query": int(
            frame.groupby("query_id").size().max()
        ),
    }


def verify_oof_fold_alignment(
    path: Path,
    folds: Any,
    fold_column: str,
) -> dict[str, Any]:
    frame = pq.read_table(
        path, columns=["query_id", "fold_id"]
    ).to_pandas()[["query_id", "fold_id"]].drop_duplicates()
    expected = folds[["query_id", fold_column]].rename(
        columns={fold_column: "expected_fold_id"}
    )
    merged = expected.merge(
        frame,
        on="query_id",
        how="left",
        validate="one_to_one",
    )
    missing = int(merged["fold_id"].isna().sum())
    mismatched = int(
        (
            merged["fold_id"].fillna(-1).astype(int)
            != merged["expected_fold_id"].astype(int)
        ).sum()
    )
    if missing or mismatched:
        raise AssertionError(
            f"OOF fold mismatch in {path}: "
            f"missing={missing}, mismatched={mismatched}"
        )
    return {
        "path": str(path),
        "queries": len(merged),
        "missing": missing,
        "mismatched": mismatched,
        "passed": True,
    }


if __name__ == "__main__":
    raise SystemExit(main())

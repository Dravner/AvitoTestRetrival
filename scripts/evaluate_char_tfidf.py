from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from src.retrieval.char_config import CharRetrievalConfig
from src.retrieval.char_tfidf import BatchCharFeatures, CharTfidfRetriever
from src.retrieval.evaluation import (
    calculate_metrics,
    load_queries,
    write_candidates,
    write_features_parquet,
)
from src.retrieval.retrieval_fusion import (
    load_bm25_score_batch,
    predictions_from_scores,
    rank_fusion,
    score_fusion,
)

LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate char TF-IDF and BM25+ fusion."
    )
    parser.add_argument("--calibration-path", required=True, type=Path)
    parser.add_argument("--index-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument(
        "--bm25-index-dir",
        type=Path,
        default=Path("artifacts/retrieval/bm25/index"),
    )
    parser.add_argument(
        "--bm25-best-config",
        type=Path,
        default=Path("artifacts/retrieval/bm25/best_config.json"),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    config = CharRetrievalConfig.from_yaml(args.config)
    records = load_queries(args.calibration_path)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    first_variant = CharTfidfRetriever.load(
        args.index_dir,
        config.index_variants[0].name,
    )
    bm25_scores, bm25_feature_arrays, _ = load_bm25_score_batch(
        records,
        first_variant.article_ids,
        args.bm25_index_dir,
        args.bm25_best_config,
    )
    bm25_metrics = calculate_metrics(
        records,
        predictions_from_scores(
            records,
            first_variant.article_ids,
            bm25_scores,
            config.candidate_top_k,
        ),
    )

    experiment_rows: list[dict[str, Any]] = [
        {
            "kind": "bm25_plus",
            "index_variant": "",
            "experiment": "selected_raw_bm25_plus",
            "fusion_method": "",
            "char_weight": "",
            "rank_constant": "",
            **bm25_metrics,
        }
    ]
    best_char: dict[str, Any] | None = None
    best_fusion: dict[str, Any] | None = None

    for variant in config.index_variants:
        LOGGER.info("Evaluating char variant %s", variant.name)
        retriever = CharTfidfRetriever.load(args.index_dir, variant.name)
        batch = retriever.batch_extract_features(
            [record.query_text for record in records],
            batch_size=config.batch_size,
        )
        variant_best: dict[str, Any] | None = None
        for experiment in config.aggregation_experiments:
            char_scores = batch.combined_scores(experiment.weights)
            metrics = calculate_metrics(
                records,
                predictions_from_scores(
                    records,
                    batch.article_ids,
                    char_scores,
                    config.candidate_top_k,
                ),
            )
            row = {
                "kind": "char_tfidf",
                "index_variant": variant.name,
                "experiment": experiment.name,
                "fusion_method": "",
                "char_weight": "",
                "rank_constant": "",
                "weights": experiment.weights,
                **metrics,
            }
            experiment_rows.append(row)
            if _is_better(row, variant_best):
                variant_best = {
                    **row,
                    "char_scores": char_scores,
                    "char_weights": experiment.weights,
                }
            if _is_better(row, best_char):
                best_char = dict(row)

        assert variant_best is not None
        char_scores = variant_best["char_scores"]
        for char_weight in config.fusion.score_weights:
            fused, _ = score_fusion(
                bm25_scores,
                char_scores,
                char_weight,
            )
            metrics = calculate_metrics(
                records,
                predictions_from_scores(
                    records,
                    batch.article_ids,
                    fused,
                    config.candidate_top_k,
                ),
            )
            row = {
                "kind": "fusion",
                "index_variant": variant.name,
                "experiment": variant_best["experiment"],
                "fusion_method": "normalized_score",
                "char_weight": char_weight,
                "rank_constant": "",
                "weights": variant_best["char_weights"],
                **metrics,
            }
            experiment_rows.append(row)
            if _is_better(row, best_fusion):
                best_fusion = dict(row)

        for rank_constant in config.fusion.rank_constants:
            for char_weight in config.fusion.rank_weights:
                fused, _ = rank_fusion(
                    bm25_scores,
                    char_scores,
                    char_weight,
                    rank_constant,
                )
                metrics = calculate_metrics(
                    records,
                    predictions_from_scores(
                        records,
                        batch.article_ids,
                        fused,
                        config.candidate_top_k,
                    ),
                )
                row = {
                    "kind": "fusion",
                    "index_variant": variant.name,
                    "experiment": variant_best["experiment"],
                    "fusion_method": "rank",
                    "char_weight": char_weight,
                    "rank_constant": rank_constant,
                    "weights": variant_best["char_weights"],
                    **metrics,
                }
                experiment_rows.append(row)
                if _is_better(row, best_fusion):
                    best_fusion = dict(row)

    assert best_char is not None and best_fusion is not None
    selected_retriever = CharTfidfRetriever.load(
        args.index_dir,
        str(best_fusion["index_variant"]),
    )
    selected_batch = selected_retriever.batch_extract_features(
        [record.query_text for record in records],
        batch_size=config.batch_size,
    )
    selected_weights = {
        str(name): float(weight)
        for name, weight in best_fusion["weights"].items()
    }
    selected_char_scores = selected_batch.combined_scores(selected_weights)
    fused_scores, fusion_arrays = _apply_selected_fusion(
        best_fusion,
        bm25_scores,
        selected_char_scores,
    )
    extra_arrays = {
        **bm25_feature_arrays,
        "char_combined_score": selected_char_scores,
        **fusion_arrays,
    }
    results = {
        record.query_id: selected_batch.results_from_scores(
            query_index=index,
            score_matrix=fused_scores,
            top_k=config.candidate_top_k,
            extra_feature_arrays=extra_arrays,
        )
        for index, record in enumerate(records)
    }
    write_candidates(
        args.output_dir / "calibration_candidates.jsonl",
        records,
        results,
    )
    write_features_parquet(
        args.output_dir / "calibration_features.parquet",
        records,
        results,
    )

    experiment_rows.sort(
        key=lambda row: (
            -float(row["map_at_10"]),
            -float(row["recall_at_100"]),
            str(row["kind"]),
            str(row["index_variant"]),
            str(row["experiment"]),
            str(row["fusion_method"]),
        )
    )
    metrics_payload = {
        "bm25_plus_baseline": experiment_rows_for_kind(
            experiment_rows,
            "bm25_plus",
        )[0],
        "best_char_tfidf": best_char,
        "best_fusion": best_fusion,
        "map_at_10_change_vs_bm25_plus": (
            float(best_fusion["map_at_10"])
            - float(bm25_metrics["map_at_10"])
        ),
        "recall_at_100_change_vs_bm25_plus": (
            float(best_fusion["recall_at_100"])
            - float(bm25_metrics["recall_at_100"])
        ),
        "experiments": experiment_rows,
    }
    _write_json(args.output_dir / "metrics.json", metrics_payload)
    _write_experiment_csv(
        args.output_dir / "experiment_results.csv",
        experiment_rows,
    )
    selected_config = {
        "index_variant": best_fusion["index_variant"],
        "char_experiment": best_fusion["experiment"],
        "char_weights": best_fusion["weights"],
        "fusion_method": best_fusion["fusion_method"],
        "char_weight": best_fusion["char_weight"],
        "rank_constant": (
            None
            if best_fusion["rank_constant"] == ""
            else best_fusion["rank_constant"]
        ),
        "candidate_top_k": config.candidate_top_k,
        "bm25_best_config": str(args.bm25_best_config),
    }
    _write_json(args.output_dir / "best_config.json", selected_config)
    _write_yaml(args.output_dir / "best_config.yaml", selected_config)
    print(
        json.dumps(
            {
                "bm25_plus_baseline": bm25_metrics,
                "best_char_tfidf": best_char,
                "best_fusion": best_fusion,
                "map_at_10_change_vs_bm25_plus": (
                    metrics_payload["map_at_10_change_vs_bm25_plus"]
                ),
                "recall_at_100_change_vs_bm25_plus": (
                    metrics_payload["recall_at_100_change_vs_bm25_plus"]
                ),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def _apply_selected_fusion(
    selected: dict[str, Any],
    bm25_scores: np.ndarray,
    char_scores: np.ndarray,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    if selected["fusion_method"] == "normalized_score":
        return score_fusion(
            bm25_scores,
            char_scores,
            float(selected["char_weight"]),
        )
    return rank_fusion(
        bm25_scores,
        char_scores,
        float(selected["char_weight"]),
        int(selected["rank_constant"]),
    )


def _is_better(
    candidate: dict[str, Any],
    current: dict[str, Any] | None,
) -> bool:
    if current is None:
        return True
    return (
        float(candidate["map_at_10"]),
        float(candidate["recall_at_100"]),
    ) > (
        float(current["map_at_10"]),
        float(current["recall_at_100"]),
    )


def experiment_rows_for_kind(
    rows: list[dict[str, Any]],
    kind: str,
) -> list[dict[str, Any]]:
    return [row for row in rows if row["kind"] == kind]


def _write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _write_yaml(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        yaml.safe_dump(value, allow_unicode=True, sort_keys=True),
        encoding="utf-8",
    )
    temporary.replace(path)


def _write_experiment_csv(
    path: Path,
    rows: list[dict[str, Any]],
) -> None:
    fieldnames = [
        "kind",
        "index_variant",
        "experiment",
        "fusion_method",
        "char_weight",
        "rank_constant",
        "map_at_10",
        "mrr_at_10",
        "recall_at_10",
        "recall_at_50",
        "recall_at_100",
        "hit_rate_at_10",
        "map_at_10_rel_1",
        "map_at_10_rel_2",
        "map_at_10_rel_3_plus",
        "weights",
    ]
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            grouped = row["map_at_10_by_relevant_count"]
            writer.writerow(
                {
                    **{
                        name: row.get(name, "")
                        for name in fieldnames
                        if name not in {
                            "map_at_10_rel_1",
                            "map_at_10_rel_2",
                            "map_at_10_rel_3_plus",
                            "weights",
                        }
                    },
                    "map_at_10_rel_1": grouped["1"],
                    "map_at_10_rel_2": grouped["2"],
                    "map_at_10_rel_3_plus": grouped["3+"],
                    "weights": json.dumps(
                        row.get("weights", {}),
                        ensure_ascii=False,
                    ),
                }
            )
    temporary.replace(path)


if __name__ == "__main__":
    raise SystemExit(main())


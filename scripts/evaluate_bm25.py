from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from src.retrieval.article_score_aggregation import (
    AggregationConfig,
    rank_feature_values,
)
from src.retrieval.bm25_plus import BM25PlusRetriever, save_manifest
from src.retrieval.config import RetrievalConfig
from src.retrieval.evaluation import (
    calculate_metrics,
    load_queries,
    write_candidates,
    write_features_parquet,
)

LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate BM25 retrieval.")
    parser.add_argument("--calibration-path", required=True, type=Path)
    parser.add_argument("--index-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/bm25.yaml"),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    config = RetrievalConfig.from_yaml(args.config)
    records = load_queries(args.calibration_path)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    experiment_outputs: list[dict[str, object]] = []
    result_cache: dict[
        tuple[str, str],
        dict[int, tuple[dict[str, dict[str, float | int]], dict[str, list[str]]]],
    ] = {}

    for tokenizer_name in sorted(config.tokenizers):
        retriever = BM25PlusRetriever.load(
            args.index_dir / f"{tokenizer_name}.pkl"
        )
        scoring_variants = [("bm25", False, None)] + [
            (f"bm25_plus_delta_{delta:g}", True, delta)
            for delta in config.bm25_plus_deltas
        ]
        for scoring_method, use_bm25_plus, delta in scoring_variants:
            retriever.use_bm25_plus = use_bm25_plus
            retriever.delta_override = delta
            cache_key = (tokenizer_name, scoring_method)
            result_cache[cache_key] = {}
            LOGGER.info("Extracting features for %s / %s", tokenizer_name, scoring_method)
            for index, record in enumerate(records, start=1):
                result_cache[cache_key][record.query_id] = retriever.extract_features(
                    record.query_text
                )
                if index % 100 == 0:
                    LOGGER.info("Processed %d/%d queries", index, len(records))

            for experiment in config.experiments:
                predictions: dict[int, list[str]] = {}
                for record in records:
                    features, best_chunk_ids = result_cache[cache_key][record.query_id]
                    ranked = rank_feature_values(
                        features,
                        experiment.weights,
                        best_chunk_ids,
                        config.candidate_top_k,
                    )
                    predictions[record.query_id] = [
                        result.article_id for result in ranked
                    ]
                metrics = calculate_metrics(records, predictions)
                experiment_outputs.append(
                    {
                        "experiment": experiment.name,
                        "tokenizer": tokenizer_name,
                        "scoring": scoring_method,
                        "weights": experiment.weights,
                        **metrics,
                    }
                )

    experiment_outputs.sort(
        key=lambda row: (
            -float(row["map_at_10"]),
            -float(row["recall_at_100"]),
            str(row["experiment"]),
            str(row["tokenizer"]),
            str(row["scoring"]),
        )
    )
    best_overall = experiment_outputs[0]
    bm25_plus_outputs = [
        row
        for row in experiment_outputs
        if str(row["scoring"]).startswith("bm25_plus")
    ]
    best_bm25_plus = bm25_plus_outputs[0]
    raw_outputs = [
        row for row in experiment_outputs if row["tokenizer"] == "raw"
    ]
    best_raw = raw_outputs[0]
    selectable_bm25_plus = [
        row
        for row in bm25_plus_outputs
        if row["tokenizer"] == config.selection_tokenizer
    ]
    if not selectable_bm25_plus:
        raise ValueError(
            "No BM25+ experiments found for selection_tokenizer="
            f"{config.selection_tokenizer}"
        )
    selected = selectable_bm25_plus[0]
    best_key = (str(selected["tokenizer"]), str(selected["scoring"]))
    best_results = {}
    best_experiment = next(
        value
        for value in config.experiments
        if value.name == selected["experiment"]
    )
    for record in records:
        features, best_chunk_ids = result_cache[best_key][record.query_id]
        best_results[record.query_id] = rank_feature_values(
            features,
            best_experiment.weights,
            best_chunk_ids,
            config.candidate_top_k,
        )

    write_candidates(
        args.output_dir / "calibration_candidates.jsonl",
        records,
        best_results,
    )
    write_features_parquet(
        args.output_dir / "calibration_features.parquet",
        records,
        best_results,
    )
    metrics_payload = {
        "selected_main_bm25_plus_experiment": selected,
        "best_bm25_plus_experiment": best_bm25_plus,
        "best_overall_experiment": best_overall,
        "best_raw_experiment": best_raw,
        "experiments": experiment_outputs,
    }
    save_manifest(args.output_dir / "metrics.json", metrics_payload)
    save_manifest(
        args.output_dir / "best_config.json",
        {
            "experiment": selected["experiment"],
            "tokenizer": selected["tokenizer"],
            "scoring": selected["scoring"],
            "delta": _delta_from_scoring(str(selected["scoring"])),
            "weights": selected["weights"],
            "candidate_top_k": config.candidate_top_k,
        },
    )
    write_experiment_csv(
        args.output_dir / "experiments.csv",
        experiment_outputs,
    )
    print(json.dumps(metrics_payload, ensure_ascii=False, indent=2))
    return 0


def _delta_from_scoring(scoring: str) -> float | None:
    prefix = "bm25_plus_delta_"
    if scoring.startswith(prefix):
        return float(scoring[len(prefix) :])
    return None


def write_experiment_csv(
    path: Path,
    rows: list[dict[str, object]],
) -> None:
    fieldnames = [
        "experiment",
        "tokenizer",
        "scoring",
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
                        key: row[key]
                        for key in fieldnames
                        if key in row and key not in {"weights"}
                    },
                    "map_at_10_rel_1": grouped["1"],
                    "map_at_10_rel_2": grouped["2"],
                    "map_at_10_rel_3_plus": grouped["3+"],
                    "weights": json.dumps(row["weights"], ensure_ascii=False),
                }
            )
    temporary.replace(path)


if __name__ == "__main__":
    raise SystemExit(main())

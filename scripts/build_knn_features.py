from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import yaml

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from src.retrieval.evaluation import QueryRecord, load_queries
from src.supervised.feature_io import write_query_article_features
from src.supervised.pipeline_utils import (
    fold_similarity_matrices,
    load_article_ids,
    load_fold_ids,
)
from src.supervised.query_knn import KNNConfig, KNNScoreBatch, QueryKNN


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build leakage-free query kNN OOF and test features."
    )
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    config: dict[str, Any] = yaml.safe_load(
        args.config.read_text(encoding="utf-8")
    )
    output_dir = Path(config["output_dir"])
    model_dir = output_dir / "fold_models"
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    calibration = load_queries(config["calibration_path"])
    test = load_queries(config["test_path"])
    article_ids = load_article_ids(config["article_metadata_path"])
    qwen_calibration = np.load(
        config["qwen_calibration_embeddings"], mmap_mode="r"
    )
    qwen_test = np.load(config["qwen_test_embeddings"], mmap_mode="r")
    experiments = knn_experiments(config)
    feature_config = parse_knn_config(
        "feature", config["feature_config"]
    )
    score_arrays: dict[str, np.ndarray] = {}
    leakage: dict[str, Any] = {"schemes": {}}

    for scheme, fold_column in (
        ("random", "random_fold"),
        ("grouped", "grouped_fold"),
    ):
        fold_ids = load_fold_ids(
            config["folds_path"], calibration, fold_column
        )
        features = empty_knn_features(
            len(calibration), len(article_ids)
        )
        scheme_report: list[dict[str, Any]] = []
        for fold in sorted(set(fold_ids.tolist())):
            validation = np.flatnonzero(fold_ids == fold)
            training = np.flatnonzero(fold_ids != fold)
            train_records = [
                calibration[int(index)] for index in training
            ]
            validation_records = [
                calibration[int(index)] for index in validation
            ]
            similarities, vectorizers = fold_similarity_matrices(
                train_records,
                validation_records,
                np.asarray(qwen_calibration[training], dtype=np.float32),
                np.asarray(qwen_calibration[validation], dtype=np.float32),
                config["representations"],
            )
            training_ids = [
                record.query_id for record in train_records
            ]
            validation_ids = [
                record.query_id for record in validation_records
            ]
            if set(training_ids) & set(validation_ids):
                raise AssertionError(f"kNN leakage in {scheme} fold {fold}")
            for experiment in experiments:
                model = QueryKNN(article_ids, experiment).fit(
                    [record.ground_truth for record in train_records],
                    query_ids=training_ids,
                )
                batch = model.score(similarities)
                score_arrays.setdefault(
                    f"{scheme}__{experiment.name}",
                    np.zeros(
                        (len(calibration), len(article_ids)),
                        dtype=np.float32,
                    ),
                )[validation] = batch.score
            feature_model = QueryKNN(
                article_ids, feature_config
            ).fit(
                [record.ground_truth for record in train_records],
                query_ids=training_ids,
            )
            feature_batch = feature_model.score(similarities)
            assign_knn_features(features, validation, feature_batch)
            joblib.dump(
                {
                    "model": feature_model,
                    "vectorizers": vectorizers,
                    "training_query_ids": training_ids,
                    "validation_query_ids": validation_ids,
                },
                model_dir / f"{scheme}_fold_{fold}.joblib",
                compress=3,
            )
            scheme_report.append(
                {
                    "fold": int(fold),
                    "training_query_count": len(training_ids),
                    "validation_query_count": len(validation_ids),
                    "overlap_count": 0,
                }
            )
        write_query_article_features(
            str(
                output_dir
                / (
                    "calibration_oof.parquet"
                    if scheme == "random"
                    else "calibration_grouped_oof.parquet"
                )
            ),
            calibration,
            article_ids,
            features,
            fold_ids=fold_ids,
        )
        leakage["schemes"][scheme] = scheme_report

    test_similarities, vectorizers = fold_similarity_matrices(
        calibration,
        test,
        np.asarray(qwen_calibration, dtype=np.float32),
        np.asarray(qwen_test, dtype=np.float32),
        config["representations"],
    )
    for experiment in experiments:
        model = QueryKNN(article_ids, experiment).fit(
            [record.ground_truth for record in calibration],
            query_ids=[record.query_id for record in calibration],
        )
        score_arrays[f"test__{experiment.name}"] = model.score(
            test_similarities
        ).score
    full_model = QueryKNN(article_ids, feature_config).fit(
        [record.ground_truth for record in calibration],
        query_ids=[record.query_id for record in calibration],
    )
    test_batch = full_model.score(test_similarities)
    write_query_article_features(
        str(output_dir / "test.parquet"),
        test,
        article_ids,
        test_batch.feature_arrays(),
    )
    joblib.dump(
        {
            "model": full_model,
            "vectorizers": vectorizers,
            "training_query_ids": [
                record.query_id for record in calibration
            ],
        },
        model_dir / "full_calibration.joblib",
        compress=3,
    )
    np.savez_compressed(output_dir / "experiment_scores.npz", **score_arrays)
    leakage["passed"] = True
    leakage["statement"] = (
        "Each OOF kNN model contains only training-fold query IDs; validation "
        "queries and their entire fold are absent from the neighbor index."
    )
    (output_dir / "leakage_report.json").write_text(
        json.dumps(leakage, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    manifest = {
        "experiments": sorted(score_arrays),
        "article_count": len(article_ids),
        "calibration_query_count": len(calibration),
        "test_query_count": len(test),
        "leakage_check_passed": True,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


def knn_experiments(config: dict[str, Any]) -> list[KNNConfig]:
    default = config["feature_config"]
    values: dict[str, KNNConfig] = {}

    def add(name: str, raw: dict[str, Any]) -> None:
        values[name] = parse_knn_config(name, raw)

    for k in config["experiments"]["k_values"]:
        add(
            f"combined_k{k}_similarity_t{default['min_similarity']}",
            {**default, "k": k},
        )
    for voting in config["experiments"]["voting"]:
        add(
            f"combined_k{default['k']}_{voting}_t{default['min_similarity']}",
            {**default, "voting": voting},
        )
    for threshold in config["experiments"]["min_similarity"]:
        add(
            f"combined_k{default['k']}_similarity_t{threshold}",
            {**default, "min_similarity": threshold},
        )
    for space, weights in config["experiments"]["space_weights"].items():
        add(
            f"{space}_k{default['k']}_similarity_t{default['min_similarity']}",
            {**default, "space_weights": weights},
        )
    return list(values.values())


def parse_knn_config(name: str, raw: dict[str, Any]) -> KNNConfig:
    return KNNConfig(
        name=name,
        k=int(raw["k"]),
        voting=str(raw["voting"]),
        min_similarity=float(raw["min_similarity"]),
        space_weights={
            str(key): float(value)
            for key, value in raw["space_weights"].items()
        },
    )


def empty_knn_features(
    query_count: int,
    article_count: int,
) -> dict[str, np.ndarray]:
    return {
        name: np.zeros(
            (query_count, article_count),
            dtype=(
                np.int32
                if name in {"knn_rank"}
                else np.int16
                if name in {
                    "knn_voter_count",
                    "knn_nearest_voter_rank",
                }
                else np.bool_
                if name == "knn_known_article"
                else np.float32
            ),
        )
        for name in (
            "knn_article_score",
            "knn_max_voter_similarity",
            "knn_mean_voter_similarity",
            "knn_voter_count",
            "knn_nearest_voter_rank",
            "knn_qwen_score",
            "knn_char_score",
            "knn_word_score",
            "knn_combined_score",
            "knn_rank",
            "knn_global_nearest_similarity",
            "knn_article_score_margin",
            "knn_known_article",
        )
    }


def assign_knn_features(
    target: dict[str, np.ndarray],
    indices: np.ndarray,
    batch: KNNScoreBatch,
) -> None:
    for name, values in batch.feature_arrays().items():
        target[name][indices] = values


if __name__ == "__main__":
    raise SystemExit(main())

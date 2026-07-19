from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from src.retrieval.dense_score_aggregation import min_max_rows
from src.retrieval.evaluation import QueryRecord, load_queries
from src.supervised.article_centroids import (
    VectorizerConfig,
    fit_transform_queries,
)
from src.supervised.query_prototypes import (
    ArticlePrototypeModel,
    PrototypeConfig,
    PrototypeScoreBatch,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build leakage-free centroid OOF and full-train test features."
    )
    parser.add_argument("--config", required=True, type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config: dict[str, Any] = yaml.safe_load(
        args.config.read_text(encoding="utf-8")
    )
    output_dir = Path(config["output_dir"])
    model_dir = output_dir / "fold_models"
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    calibration = load_queries(config["calibration_path"])
    test = load_queries(config["test_path"])
    article_ids = [
        str(value)
        for value in pq.read_table(
            config["article_metadata_path"], columns=["article_id"]
        )["article_id"].to_pylist()
    ]
    fold_table = pq.read_table(config["folds_path"])
    fold_rows = {
        int(query_id): {
            "random": int(random_fold),
            "grouped": int(grouped_fold),
        }
        for query_id, random_fold, grouped_fold in zip(
            fold_table["query_id"].to_pylist(),
            fold_table["random_fold"].to_pylist(),
            fold_table["grouped_fold"].to_pylist(),
            strict=True,
        )
    }
    if set(fold_rows) != {record.query_id for record in calibration}:
        raise ValueError("Fold assignments do not match calibration queries")

    qwen_calibration = np.load(
        config["qwen_calibration_embeddings"], mmap_mode="r"
    )
    qwen_test = np.load(config["qwen_test_embeddings"], mmap_mode="r")
    if qwen_calibration.shape[0] != len(calibration):
        raise ValueError("Qwen calibration embeddings have wrong row count")
    experiment_specs = prototype_experiments(config)
    score_arrays: dict[str, np.ndarray] = {}
    leakage_report: dict[str, Any] = {"schemes": {}}

    for scheme, fold_column in (
        ("random", "random"),
        ("grouped", "grouped"),
    ):
        fold_ids = np.asarray(
            [fold_rows[record.query_id][fold_column] for record in calibration],
            dtype=np.int16,
        )
        scheme_features = empty_feature_arrays(
            len(calibration), len(article_ids)
        )
        scheme_leakage: list[dict[str, Any]] = []
        for fold in sorted(set(fold_ids.tolist())):
            validation = np.flatnonzero(fold_ids == fold)
            training = np.flatnonzero(fold_ids != fold)
            overlap = set(training.tolist()) & set(validation.tolist())
            if overlap:
                raise AssertionError(f"Leakage in {scheme} fold {fold}")
            train_records = [calibration[int(index)] for index in training]
            validation_records = [
                calibration[int(index)] for index in validation
            ]
            representations, vectorizers = fold_representations(
                train_records,
                validation_records,
                np.asarray(qwen_calibration[training], dtype=np.float32),
                np.asarray(qwen_calibration[validation], dtype=np.float32),
                config,
            )
            fold_training_ids = [record.query_id for record in train_records]
            fold_validation_ids = [
                record.query_id for record in validation_records
            ]
            leakage_entry = {
                "fold": int(fold),
                "training_query_count": len(training),
                "validation_query_count": len(validation),
                "overlap_count": 0,
                "spaces": {},
            }
            for space, (train_matrix, validation_matrix) in representations.items():
                selected_model: ArticlePrototypeModel | None = None
                for prototype_config in experiment_specs:
                    model = make_model(
                        article_ids, prototype_config, config
                    ).fit(
                        train_matrix,
                        [record.ground_truth for record in train_records],
                        query_ids=fold_training_ids,
                    )
                    batch = model.score(validation_matrix)
                    key = experiment_key(
                        scheme, space, prototype_config.name
                    )
                    target = score_arrays.setdefault(
                        key,
                        np.full(
                            (len(calibration), len(article_ids)),
                            -1.0,
                            dtype=np.float32,
                        ),
                    )
                    target[validation] = batch.score
                    if is_feature_experiment(prototype_config, config):
                        selected_model = model
                        assign_features(
                            scheme_features,
                            space,
                            validation,
                            batch,
                        )
                if selected_model is None:
                    raise ValueError("Configured feature prototype is missing")
                model_ids = set(selected_model.training_query_ids)
                validation_id_set = set(fold_validation_ids)
                if model_ids & validation_id_set:
                    raise AssertionError(
                        f"Centroid leakage in {scheme}/{fold}/{space}"
                    )
                joblib.dump(
                    {
                        "model": selected_model,
                        "vectorizer": vectorizers.get(space),
                        "training_query_ids": sorted(model_ids),
                        "validation_query_ids": sorted(validation_id_set),
                    },
                    model_dir / f"{scheme}_fold_{fold}_{space}.joblib",
                    compress=3,
                )
                leakage_entry["spaces"][space] = {
                    "training_ids_in_model": len(model_ids),
                    "validation_ids_seen": 0,
                }
            scheme_leakage.append(leakage_entry)
        add_combined_features(scheme_features)
        write_pair_features(
            output_dir
            / (
                "calibration_oof.parquet"
                if scheme == "random"
                else "calibration_grouped_oof.parquet"
            ),
            calibration,
            article_ids,
            scheme_features,
            fold_ids,
        )
        leakage_report["schemes"][scheme] = scheme_leakage

    full_representations, full_vectorizers = fold_representations(
        calibration,
        test,
        np.asarray(qwen_calibration, dtype=np.float32),
        np.asarray(qwen_test, dtype=np.float32),
        config,
    )
    test_features = empty_feature_arrays(len(test), len(article_ids))
    for space, (train_matrix, test_matrix) in full_representations.items():
        selected_model = None
        for prototype_config in experiment_specs:
            model = make_model(
                article_ids, prototype_config, config
            ).fit(
                train_matrix,
                [record.ground_truth for record in calibration],
                query_ids=[record.query_id for record in calibration],
            )
            batch = model.score(test_matrix)
            score_arrays[
                experiment_key("test", space, prototype_config.name)
            ] = batch.score
            if is_feature_experiment(prototype_config, config):
                selected_model = model
                assign_features(
                    test_features,
                    space,
                    np.arange(len(test)),
                    batch,
                )
        joblib.dump(
            {
                "model": selected_model,
                "vectorizer": full_vectorizers.get(space),
                "training_query_ids": [
                    record.query_id for record in calibration
                ],
            },
            model_dir / f"full_calibration_{space}.joblib",
            compress=3,
        )
    add_combined_features(test_features)
    write_pair_features(
        output_dir / "test.parquet",
        test,
        article_ids,
        test_features,
        fold_ids=None,
    )
    np.savez_compressed(output_dir / "experiment_scores.npz", **score_arrays)
    leakage_report["passed"] = True
    leakage_report["statement"] = (
        "Every OOF centroid model stores train query IDs; their intersection "
        "with the scored validation query IDs is empty."
    )
    (output_dir / "leakage_report.json").write_text(
        json.dumps(leakage_report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    manifest = {
        "calibration_queries": len(calibration),
        "test_queries": len(test),
        "articles": len(article_ids),
        "pair_rows_per_split": len(calibration) * len(article_ids),
        "experiments": sorted(score_arrays),
        "leakage_check_passed": True,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


def prototype_experiments(
    config: dict[str, Any],
) -> list[PrototypeConfig]:
    values: list[PrototypeConfig] = []
    temperature = float(
        config["prototypes"].get("softmax_temperature", 0.08)
    )
    for value in config["prototypes"]["experiments"]:
        for aggregation in config["prototypes"]["aggregations"]:
            values.append(
                PrototypeConfig(
                    name=f"{value['name']}__{aggregation}",
                    multiple=bool(value["multiple"]),
                    weighting=str(value["weighting"]),
                    aggregation=str(aggregation),
                    frequency_prior_exponent=float(
                        value.get("frequency_prior_exponent", 0.0)
                    ),
                    softmax_temperature=temperature,
                )
            )
    return values


def make_model(
    article_ids: list[str],
    prototype_config: PrototypeConfig,
    config: dict[str, Any],
) -> ArticlePrototypeModel:
    return ArticlePrototypeModel(
        article_ids,
        prototype_config,
        random_state=int(config["random_state"]),
        prototype_thresholds=tuple(
            int(value) for value in config["prototypes"]["thresholds"]
        ),
        max_prototypes=int(config["prototypes"]["max_prototypes"]),
    )


def fold_representations(
    training: list[QueryRecord],
    validation: list[QueryRecord],
    qwen_training: np.ndarray,
    qwen_validation: np.ndarray,
    config: dict[str, Any],
) -> tuple[dict[str, tuple[Any, Any]], dict[str, Any]]:
    train_texts = [record.query_text for record in training]
    validation_texts = [record.query_text for record in validation]
    representations: dict[str, tuple[Any, Any]] = {
        "qwen": (qwen_training, qwen_validation)
    }
    vectorizers: dict[str, Any] = {"qwen": None}
    for space in ("char", "word"):
        raw = config["representations"][space]
        vectorizer, train_matrix, validation_matrix = fit_transform_queries(
            train_texts,
            validation_texts,
            VectorizerConfig(
                analyzer=str(raw["analyzer"]),
                ngram_range=tuple(raw["ngram_range"]),
                min_df=int(raw["min_df"]),
                max_features=(
                    None
                    if raw.get("max_features") is None
                    else int(raw["max_features"])
                ),
                sublinear_tf=bool(raw["sublinear_tf"]),
            ),
        )
        representations[space] = (train_matrix, validation_matrix)
        vectorizers[space] = vectorizer
    return representations, vectorizers


def is_feature_experiment(
    prototype_config: PrototypeConfig,
    config: dict[str, Any],
) -> bool:
    expected = (
        f"{config['prototypes']['feature_variant']}__"
        f"{config['prototypes']['feature_aggregation']}"
    )
    return prototype_config.name == expected


def experiment_key(scheme: str, space: str, name: str) -> str:
    return f"{scheme}__{space}__{name}"


def empty_feature_arrays(
    query_count: int,
    article_count: int,
) -> dict[str, np.ndarray]:
    result: dict[str, np.ndarray] = {}
    for space in ("qwen", "char", "word"):
        for name in (
            "score",
            "max_similarity",
            "top2_mean",
            "prototype_margin",
            "global_similarity",
        ):
            result[f"centroid_{space}_{name}"] = np.zeros(
                (query_count, article_count), dtype=np.float32
            )
        for name, dtype in (
            ("nearest_prototype", np.int16),
            ("rank", np.int32),
            ("train_frequency", np.int32),
            ("prototype_count", np.int16),
        ):
            result[f"centroid_{space}_{name}"] = np.zeros(
                (query_count, article_count), dtype=dtype
            )
    return result


def assign_features(
    target: dict[str, np.ndarray],
    space: str,
    query_indices: np.ndarray,
    batch: PrototypeScoreBatch,
) -> None:
    for name, values in batch.feature_arrays(
        f"centroid_{space}"
    ).items():
        target[name][query_indices] = values


def add_combined_features(features: dict[str, np.ndarray]) -> None:
    scores = [
        min_max_rows(features[f"centroid_{space}_score"])
        for space in ("qwen", "char", "word")
    ]
    combined = (
        np.float32(0.6) * scores[0]
        + np.float32(0.2) * scores[1]
        + np.float32(0.2) * scores[2]
    )
    features["centroid_combined_score"] = combined
    order = np.argsort(-combined, axis=1, kind="stable")
    ranks = np.empty(combined.shape, dtype=np.int32)
    rows = np.arange(combined.shape[0])[:, None]
    ranks[rows, order] = np.arange(1, combined.shape[1] + 1)
    features["centroid_combined_rank"] = ranks


def write_pair_features(
    path: Path,
    records: list[QueryRecord],
    article_ids: list[str],
    features: dict[str, np.ndarray],
    fold_ids: np.ndarray | None,
) -> None:
    query_count = len(records)
    article_count = len(article_ids)
    query_ids = np.repeat(
        np.asarray([record.query_id for record in records], dtype=np.int32),
        article_count,
    )
    article_values = np.tile(
        np.asarray(article_ids, dtype=object), query_count
    )
    relevant = np.zeros(query_count * article_count, dtype=np.bool_)
    article_position = {
        article_id: index for index, article_id in enumerate(article_ids)
    }
    for query_index, record in enumerate(records):
        for article_id in record.ground_truth:
            position = article_position.get(article_id)
            if position is not None:
                relevant[query_index * article_count + position] = True
    columns: dict[str, Any] = {
        "query_id": query_ids,
        "article_id": article_values,
        "is_relevant": relevant,
    }
    if fold_ids is not None:
        columns["fold_id"] = np.repeat(fold_ids, article_count)
    for name, values in features.items():
        columns[name] = values.reshape(-1)
    table = pa.Table.from_pydict(columns)
    temporary = path.with_suffix(path.suffix + ".tmp")
    pq.write_table(table, temporary, compression="zstd")
    temporary.replace(path)


if __name__ == "__main__":
    raise SystemExit(main())

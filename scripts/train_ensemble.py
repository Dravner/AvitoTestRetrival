from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import psutil
import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from catboost import CatBoostRanker, Pool

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from src.ltr.catboost_ranker import (
    RankerParameters,
    candidate_subset,
    make_pool,
    sort_groups,
)
from src.ltr.metrics import ranking_metrics


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Train fixed-fold CatBoost models for multiple seeds."
    )
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    config: dict[str, Any] = yaml.safe_load(
        args.config.read_text(encoding="utf-8")
    )
    output_dir = Path(config["paths"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "training_manifest.json"
    previous_manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.exists()
        else {}
    )
    selected = json.loads(
        Path(config["paths"]["selected_ltr_config"]).read_text(
            encoding="utf-8"
        )
    )
    feature_names = list(selected["feature_names"])
    parameters = RankerParameters(**selected["parameters"])
    seeds = list(map(int, config["seeds"]))
    folds = int(config["folds"])
    if folds != 5:
        raise ValueError("Final ensemble must use exactly 5 folds")
    if len(seeds) not in {2, 3}:
        raise ValueError("Ensemble must use 2 or 3 seeds")
    random_frame = pq.read_table(
        config["paths"]["calibration_random_dataset"]
    ).to_pandas()
    grouped_frame = pq.read_table(
        config["paths"]["calibration_grouped_dataset"]
    ).to_pandas()
    test_frame = pq.read_table(
        config["paths"]["test_dataset"]
    ).to_pandas()
    process = psutil.Process(os.getpid())
    started = time.perf_counter()
    random_scores, test_scores, random_metrics = train_scheme(
        random_frame,
        feature_names,
        parameters,
        seeds,
        folds,
        model_dir=output_dir / "models",
        config=config,
        test_frame=test_frame,
    )
    grouped_scores: pd.DataFrame | None = None
    grouped_metrics: pd.DataFrame | None = None
    if bool(config["grouped_cv"]["enabled"]):
        grouped_scores, grouped_test_scores, grouped_metrics = train_scheme(
            grouped_frame,
            feature_names,
            parameters,
            seeds,
            folds,
            model_dir=output_dir / "grouped_models",
            config=config,
            test_frame=(
                test_frame
                if bool(
                    config["grouped_cv"].get(
                        "save_test_scores", True
                    )
                )
                else None
            ),
        )
    else:
        grouped_test_scores = None
    write_parquet(
        random_scores, output_dir / "oof_model_scores.parquet"
    )
    assert test_scores is not None
    write_parquet(
        test_scores, output_dir / "test_model_scores.parquet"
    )
    random_metrics.to_csv(
        output_dir / "model_metrics.csv", index=False
    )
    if grouped_scores is not None and grouped_metrics is not None:
        write_parquet(
            grouped_scores,
            output_dir / "grouped_oof_model_scores.parquet",
        )
        grouped_metrics.to_csv(
            output_dir / "grouped_model_metrics.csv", index=False
        )
        if grouped_test_scores is not None:
            write_parquet(
                grouped_test_scores,
                output_dir / "grouped_test_model_scores.parquet",
            )
    execution_elapsed_seconds = time.perf_counter() - started
    newly_trained_model_count = int(
        (random_metrics["fit_seconds"] > 0).sum()
        + (
            (grouped_metrics["fit_seconds"] > 0).sum()
            if grouped_metrics is not None
            else 0
        )
    )
    previous_training_seconds = previous_manifest.get(
        "training_elapsed_seconds",
        previous_manifest.get("elapsed_seconds"),
    )
    training_elapsed_seconds = (
        execution_elapsed_seconds
        if newly_trained_model_count > 0
        else previous_training_seconds
    )
    current_peak_rss = process.memory_info().rss / (1024 * 1024)
    manifest = {
        "folds": folds,
        "seeds": seeds,
        "final_model_count": folds * len(seeds),
        "grouped_diagnostic_model_count": (
            folds * len(seeds)
            if bool(config["grouped_cv"]["enabled"])
            else 0
        ),
        "feature_count": len(feature_names),
        "parameters": asdict(parameters),
        "reproducibility": config.get("reproducibility", {}),
        "fold_assignments_reused": True,
        "random_oof_rows": len(random_scores),
        "test_score_rows": len(test_scores),
        "grouped_oof_rows": (
            len(grouped_scores)
            if grouped_scores is not None
            else 0
        ),
        "grouped_test_score_rows": (
            len(grouped_test_scores)
            if grouped_test_scores is not None
            else 0
        ),
        "training_elapsed_seconds": training_elapsed_seconds,
        "latest_execution_elapsed_seconds": execution_elapsed_seconds,
        "newly_trained_model_count_latest": newly_trained_model_count,
        "cached_model_count_latest": (
            folds
            * len(seeds)
            * (
                2
                if bool(config["grouped_cv"]["enabled"])
                else 1
            )
            - newly_trained_model_count
        ),
        "peak_rss_mb_observed": max(
            float(
                previous_manifest.get(
                    "peak_rss_mb_observed", 0.0
                )
            ),
            current_peak_rss,
        ),
        "library_versions": library_versions(),
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


def train_scheme(
    frame: pd.DataFrame,
    feature_names: Sequence[str],
    parameters: RankerParameters,
    seeds: Sequence[int],
    folds: int,
    *,
    model_dir: Path,
    config: dict[str, Any],
    test_frame: pd.DataFrame | None,
) -> tuple[pd.DataFrame, pd.DataFrame | None, pd.DataFrame]:
    selected_frame = candidate_subset(
        frame, parameters.candidate_count
    )
    selected_test = (
        sort_groups(
            candidate_subset(
                test_frame, parameters.candidate_count
            )
        )
        if test_frame is not None
        else None
    )
    test_pool = (
        Pool(
            selected_test[list(feature_names)],
            group_id=selected_test["group_id"],
            feature_names=list(feature_names),
        )
        if selected_test is not None
        else None
    )
    oof_rows: list[pd.DataFrame] = []
    test_rows: list[pd.DataFrame] = []
    metric_rows: list[dict[str, Any]] = []
    training_hashes: dict[int, str] = {}
    for fold in range(folds):
        training = sort_groups(
            selected_frame[selected_frame["fold_id"] != fold].copy()
        )
        training_hashes[fold] = training_dataset_hash(
            training, feature_names
        )
    config_hash = configuration_hash(
        parameters, feature_names, config
    )
    for seed in seeds:
        for fold in range(folds):
            set_global_seed(seed)
            training = sort_groups(
                selected_frame[
                    selected_frame["fold_id"] != fold
                ].copy()
            )
            validation = sort_groups(
                selected_frame[
                    selected_frame["fold_id"] == fold
                ].copy()
            )
            model_id = f"seed_{seed}_fold_{fold}"
            seed_dir = model_dir / f"seed_{seed}"
            seed_dir.mkdir(parents=True, exist_ok=True)
            model_path = seed_dir / f"fold_{fold}.cbm"
            metadata_path = seed_dir / f"fold_{fold}.json"
            training_hash = training_hashes[fold]
            model = load_cached_model(
                model_path,
                metadata_path,
                expected_training_hash=training_hash,
                expected_config_hash=config_hash,
            )
            fit_seconds = 0.0
            if model is None:
                model = CatBoostRanker(
                    loss_function=parameters.loss_function,
                    eval_metric="MAP:top=10",
                    iterations=parameters.iterations,
                    learning_rate=parameters.learning_rate,
                    depth=parameters.depth,
                    l2_leaf_reg=parameters.l2_leaf_reg,
                    random_strength=parameters.random_strength,
                    bagging_temperature=parameters.bagging_temperature,
                    border_count=parameters.border_count,
                    random_seed=seed,
                    use_best_model=True,
                    allow_writing_files=False,
                    thread_count=int(config["thread_count"]),
                    verbose=False,
                )
                fit_started = time.perf_counter()
                model.fit(
                    make_pool(training, feature_names),
                    eval_set=make_pool(validation, feature_names),
                    early_stopping_rounds=int(
                        config["training"][
                            "early_stopping_rounds"
                        ]
                    ),
                    verbose=False,
                )
                fit_seconds = time.perf_counter() - fit_started
                model.save_model(model_path)
            validation_predictions = model.predict(
                make_pool(validation, feature_names)
            ).astype(np.float32)
            validation_metrics = ranking_metrics(
                validation.assign(
                    prediction=validation_predictions
                ),
                "prediction",
            )
            best_iteration = int(model.get_best_iteration())
            metadata = {
                "model_id": model_id,
                "seed": seed,
                "fold": fold,
                "feature_names": list(feature_names),
                "feature_count": len(feature_names),
                "parameters": asdict(parameters),
                "best_iteration": best_iteration,
                "validation_metrics": validation_metrics,
                "training_dataset_hash": training_hash,
                "configuration_hash": config_hash,
                "training_query_count": int(
                    training["query_id"].nunique()
                ),
                "validation_query_count": int(
                    validation["query_id"].nunique()
                ),
                "fit_seconds": fit_seconds,
                "fold_assignments_reused": True,
            }
            metadata_path.write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2)
                + "\n",
                encoding="utf-8",
            )
            oof_rows.append(
                validation[
                    [
                        "query_id",
                        "article_id",
                        "label",
                        "fold_id",
                    ]
                ].assign(
                    seed=seed,
                    model_id=model_id,
                    raw_score=validation_predictions,
                )
            )
            metric_rows.append(
                {
                    "model_id": model_id,
                    "seed": seed,
                    "fold_id": fold,
                    "best_iteration": best_iteration,
                    "validation_map_at_10": validation_metrics[
                        "map_at_10"
                    ],
                    "validation_mrr_at_10": validation_metrics[
                        "mrr_at_10"
                    ],
                    "validation_recall_at_10": validation_metrics[
                        "recall_at_10"
                    ],
                    "fit_seconds": fit_seconds,
                    "training_dataset_hash": training_hash,
                    "configuration_hash": config_hash,
                }
            )
            if selected_test is not None and test_pool is not None:
                test_predictions = model.predict(test_pool).astype(
                    np.float32
                )
                test_rows.append(
                    selected_test[
                        [
                            "query_id",
                            "article_id",
                            "candidate_rank",
                        ]
                    ].assign(
                        fold_id=fold,
                        seed=seed,
                        model_id=model_id,
                        raw_score=test_predictions,
                    )
                )
            print(
                json.dumps(
                    {
                        "model_id": model_id,
                        "cached": fit_seconds == 0.0,
                        "best_iteration": best_iteration,
                        **validation_metrics,
                    },
                    ensure_ascii=False,
                )
            )
    return (
        pd.concat(oof_rows, ignore_index=True),
        (
            pd.concat(test_rows, ignore_index=True)
            if test_rows
            else None
        ),
        pd.DataFrame(metric_rows),
    )


def load_cached_model(
    model_path: Path,
    metadata_path: Path,
    *,
    expected_training_hash: str,
    expected_config_hash: str,
) -> CatBoostRanker | None:
    if not model_path.exists() or not metadata_path.exists():
        return None
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if (
        metadata.get("training_dataset_hash")
        != expected_training_hash
        or metadata.get("configuration_hash") != expected_config_hash
    ):
        return None
    model = CatBoostRanker()
    model.load_model(model_path)
    return model


def training_dataset_hash(
    frame: pd.DataFrame, feature_names: Sequence[str]
) -> str:
    columns = [
        "query_id",
        "article_id",
        "label",
        "fold_id",
        *feature_names,
    ]
    hashes = pd.util.hash_pandas_object(
        frame[columns], index=False
    ).to_numpy(dtype=np.uint64)
    digest = hashlib.sha256()
    digest.update(hashes.tobytes())
    digest.update("\n".join(feature_names).encode("utf-8"))
    return digest.hexdigest()


def configuration_hash(
    parameters: RankerParameters,
    feature_names: Sequence[str],
    config: dict[str, Any],
) -> str:
    value = {
        "parameters": asdict(parameters),
        "feature_names": list(feature_names),
        "early_stopping_rounds": config["training"][
            "early_stopping_rounds"
        ],
        "catboost_version": library_versions()["catboost"],
    }
    return hashlib.sha256(
        json.dumps(value, sort_keys=True).encode("utf-8")
    ).hexdigest()


def set_global_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if hasattr(torch, "use_deterministic_algorithms"):
            torch.use_deterministic_algorithms(
                True, warn_only=True
            )
    except ImportError:
        pass


def library_versions() -> dict[str, str]:
    import catboost
    import numpy
    import pandas
    import pyarrow
    import sklearn

    return {
        "catboost": str(catboost.__version__),
        "numpy": str(numpy.__version__),
        "pandas": str(pandas.__version__),
        "pyarrow": str(pyarrow.__version__),
        "scikit_learn": str(sklearn.__version__),
    }


def write_parquet(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.Table.from_pandas(frame, preserve_index=False),
        path,
        compression="zstd",
    )


if __name__ == "__main__":
    raise SystemExit(main())

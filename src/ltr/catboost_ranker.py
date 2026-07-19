from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRanker, Pool
from sklearn.linear_model import LogisticRegression

from src.ltr.metrics import ranking_metrics


@dataclass(frozen=True, slots=True)
class RankerParameters:
    name: str
    loss_function: str
    depth: int
    learning_rate: float
    iterations: int
    l2_leaf_reg: float
    random_strength: float
    bagging_temperature: float
    border_count: int
    candidate_count: int


@dataclass(slots=True)
class CVResult:
    name: str
    model_kind: str
    parameters: dict[str, Any]
    fold_metrics: list[dict[str, Any]]
    oof_metrics: dict[str, float]
    oof_scores: np.ndarray
    best_iterations: list[int]


def catboost_ranker_cv(
    frame: pd.DataFrame,
    feature_names: Sequence[str],
    parameters: RankerParameters,
    *,
    output_dir: str | Path,
    random_seed: int,
    early_stopping_rounds: int,
    thread_count: int,
    save_models: bool,
) -> CVResult:
    filtered = candidate_subset(frame, parameters.candidate_count)
    scores = np.full(len(frame), np.nan, dtype=np.float32)
    fold_metrics: list[dict[str, Any]] = []
    best_iterations: list[int] = []
    model_dir = Path(output_dir)
    if save_models:
        model_dir.mkdir(parents=True, exist_ok=True)
    for fold in sorted(filtered["fold_id"].unique()):
        training = filtered[filtered["fold_id"] != fold].copy()
        validation = filtered[filtered["fold_id"] == fold].copy()
        training = sort_groups(training)
        validation = sort_groups(validation)
        train_pool = make_pool(training, feature_names)
        validation_pool = make_pool(validation, feature_names)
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
            random_seed=random_seed + int(fold),
            use_best_model=True,
            allow_writing_files=False,
            thread_count=thread_count,
            verbose=False,
        )
        model.fit(
            train_pool,
            eval_set=validation_pool,
            early_stopping_rounds=early_stopping_rounds,
            verbose=False,
        )
        predictions = model.predict(validation_pool).astype(np.float32)
        scores[validation.index.to_numpy()] = predictions
        metrics = ranking_metrics(
            validation.assign(_prediction=predictions),
            "_prediction",
        )
        best_iteration = int(model.get_best_iteration())
        best_iterations.append(best_iteration)
        fold_metrics.append(
            {
                "fold": int(fold),
                "query_count": int(validation["query_id"].nunique()),
                "row_count": len(validation),
                "best_iteration": best_iteration,
                **metrics,
            }
        )
        if save_models:
            model.save_model(
                model_dir / f"fold_{int(fold)}.cbm"
            )
    evaluated = ~np.isnan(scores)
    scored_frame = frame.loc[evaluated].copy()
    scored_frame["_prediction"] = scores[evaluated]
    return CVResult(
        name=parameters.name,
        model_kind="CatBoostRanker",
        parameters=asdict(parameters),
        fold_metrics=fold_metrics,
        oof_metrics=ranking_metrics(scored_frame, "_prediction"),
        oof_scores=scores,
        best_iterations=best_iterations,
    )


def logistic_regression_cv(
    frame: pd.DataFrame,
    feature_names: Sequence[str],
    *,
    candidate_count: int,
    random_seed: int,
) -> CVResult:
    filtered = candidate_subset(frame, candidate_count)
    scores = np.full(len(frame), np.nan, dtype=np.float32)
    fold_metrics: list[dict[str, Any]] = []
    for fold in sorted(filtered["fold_id"].unique()):
        training = filtered[filtered["fold_id"] != fold]
        validation = filtered[filtered["fold_id"] == fold]
        model = LogisticRegression(
            max_iter=500,
            class_weight="balanced",
            random_state=random_seed + int(fold),
            solver="liblinear",
        )
        model.fit(training[list(feature_names)], training["label"])
        predictions = model.predict_proba(
            validation[list(feature_names)]
        )[:, 1].astype(np.float32)
        scores[validation.index.to_numpy()] = predictions
        fold_metrics.append(
            {
                "fold": int(fold),
                **ranking_metrics(
                    validation.assign(_prediction=predictions),
                    "_prediction",
                ),
            }
        )
    evaluated = ~np.isnan(scores)
    scored = frame.loc[evaluated].copy()
    scored["_prediction"] = scores[evaluated]
    return CVResult(
        name="logistic_regression",
        model_kind="LogisticRegression",
        parameters={"candidate_count": candidate_count},
        fold_metrics=fold_metrics,
        oof_metrics=ranking_metrics(scored, "_prediction"),
        oof_scores=scores,
        best_iterations=[],
    )


def catboost_classifier_cv(
    frame: pd.DataFrame,
    feature_names: Sequence[str],
    *,
    candidate_count: int,
    random_seed: int,
    thread_count: int,
) -> CVResult:
    filtered = candidate_subset(frame, candidate_count)
    scores = np.full(len(frame), np.nan, dtype=np.float32)
    fold_metrics: list[dict[str, Any]] = []
    best_iterations: list[int] = []
    for fold in sorted(filtered["fold_id"].unique()):
        training = filtered[filtered["fold_id"] != fold]
        validation = filtered[filtered["fold_id"] == fold]
        model = CatBoostClassifier(
            loss_function="Logloss",
            eval_metric="AUC",
            iterations=300,
            learning_rate=0.05,
            depth=6,
            l2_leaf_reg=5.0,
            random_seed=random_seed + int(fold),
            auto_class_weights="Balanced",
            use_best_model=True,
            allow_writing_files=False,
            thread_count=thread_count,
            verbose=False,
        )
        model.fit(
            training[list(feature_names)],
            training["label"],
            eval_set=(
                validation[list(feature_names)],
                validation["label"],
            ),
            early_stopping_rounds=50,
            verbose=False,
        )
        predictions = model.predict_proba(
            validation[list(feature_names)]
        )[:, 1].astype(np.float32)
        scores[validation.index.to_numpy()] = predictions
        best_iteration = int(model.get_best_iteration())
        best_iterations.append(best_iteration)
        fold_metrics.append(
            {
                "fold": int(fold),
                "best_iteration": best_iteration,
                **ranking_metrics(
                    validation.assign(_prediction=predictions),
                    "_prediction",
                ),
            }
        )
    evaluated = ~np.isnan(scores)
    scored = frame.loc[evaluated].copy()
    scored["_prediction"] = scores[evaluated]
    return CVResult(
        name="catboost_classifier",
        model_kind="CatBoostClassifier",
        parameters={"candidate_count": candidate_count},
        fold_metrics=fold_metrics,
        oof_metrics=ranking_metrics(scored, "_prediction"),
        oof_scores=scores,
        best_iterations=best_iterations,
    )


def train_selected_fold_models(
    frame: pd.DataFrame,
    test: pd.DataFrame,
    feature_names: Sequence[str],
    parameters: RankerParameters,
    *,
    output_dir: str | Path,
    random_seed: int,
    thread_count: int,
) -> tuple[np.ndarray, list[dict[str, Any]], list[np.ndarray]]:
    training_frame = candidate_subset(frame, parameters.candidate_count)
    test_frame = candidate_subset(test, parameters.candidate_count)
    test_predictions: list[np.ndarray] = []
    importance_rows: list[dict[str, Any]] = []
    fold_raw_scores: list[np.ndarray] = []
    model_dir = Path(output_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    iterations = max(1, parameters.iterations)
    for fold in sorted(training_frame["fold_id"].unique()):
        training = sort_groups(
            training_frame[training_frame["fold_id"] != fold].copy()
        )
        model = CatBoostRanker(
            loss_function=parameters.loss_function,
            iterations=iterations,
            learning_rate=parameters.learning_rate,
            depth=parameters.depth,
            l2_leaf_reg=parameters.l2_leaf_reg,
            random_strength=parameters.random_strength,
            bagging_temperature=parameters.bagging_temperature,
            border_count=parameters.border_count,
            random_seed=random_seed + int(fold),
            allow_writing_files=False,
            thread_count=thread_count,
            verbose=False,
        )
        model.fit(make_pool(training, feature_names), verbose=False)
        model.save_model(model_dir / f"fold_{int(fold)}.cbm")
        raw = np.zeros(len(test), dtype=np.float32)
        selected_test = sort_groups(test_frame.copy())
        selected_scores = model.predict(
            make_pool(selected_test, feature_names, labels=False)
        ).astype(np.float32)
        raw[selected_test.index.to_numpy()] = selected_scores
        fold_raw_scores.append(raw)
        test_predictions.append(raw)
        for name, importance in zip(
            feature_names,
            model.get_feature_importance(),
            strict=True,
        ):
            importance_rows.append(
                {
                    "fold": int(fold),
                    "feature": name,
                    "importance": float(importance),
                }
            )
    return (
        np.mean(np.vstack(test_predictions), axis=0),
        importance_rows,
        fold_raw_scores,
    )


def candidate_subset(
    frame: pd.DataFrame, candidate_count: int
) -> pd.DataFrame:
    return frame[
        (frame["candidate_rank"] <= candidate_count)
        | (frame["label"] == 1)
    ].copy()


def sort_groups(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.sort_values(
        ["query_id", "candidate_rank", "article_id"], kind="stable"
    )


def make_pool(
    frame: pd.DataFrame,
    feature_names: Sequence[str],
    *,
    labels: bool = True,
) -> Pool:
    return Pool(
        data=frame[list(feature_names)],
        label=frame["label"] if labels else None,
        group_id=frame["group_id"],
        feature_names=list(feature_names),
    )


def save_cv_result(path: str | Path, result: CVResult) -> None:
    value = {
        "name": result.name,
        "model_kind": result.model_kind,
        "parameters": result.parameters,
        "fold_metrics": result.fold_metrics,
        "oof_metrics": result.oof_metrics,
        "best_iterations": result.best_iterations,
    }
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

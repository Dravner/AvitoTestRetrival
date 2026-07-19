from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from src.retrieval.evaluation import QueryRecord, calculate_metrics


@dataclass(frozen=True, slots=True)
class ScoreConfiguration:
    name: str
    scores: np.ndarray
    metadata: dict[str, Any]


@dataclass(slots=True)
class OOFSelection:
    oof_scores: np.ndarray
    final_configuration: ScoreConfiguration
    selected_by_fold: list[str]
    oof_metrics: dict[str, Any]
    fixed_results: list[dict[str, Any]]


def select_oof(
    records: Sequence[QueryRecord],
    article_ids: list[str],
    configurations: list[ScoreConfiguration],
    folds: int,
    top_k: int,
) -> OOFSelection:
    fold_ids = np.asarray(
        [record.query_id % folds for record in records],
        dtype=np.int32,
    )
    fixed_results = [
        {
            "name": configuration.name,
            **configuration.metadata,
            **metrics_for_scores(
                records,
                article_ids,
                configuration.scores,
                top_k,
            ),
            "cv_mean_map_at_10": float(
                np.mean(
                    [
                        metrics_for_indices(
                            records,
                            article_ids,
                            configuration.scores,
                            np.flatnonzero(fold_ids == fold),
                            top_k,
                        )["map_at_10"]
                        for fold in range(folds)
                    ]
                )
            ),
        }
        for configuration in configurations
    ]
    fixed_lookup = {row["name"]: row for row in fixed_results}
    selected_names: list[str] = []
    oof_scores = np.zeros_like(configurations[0].scores, dtype=np.float32)

    for fold in range(folds):
        heldout = np.flatnonzero(fold_ids == fold)
        training = np.flatnonzero(fold_ids != fold)
        scored_configurations: list[
            tuple[ScoreConfiguration, dict[str, Any]]
        ] = [
            (
                configuration,
                metrics_for_indices(
                    records,
                    article_ids,
                    configuration.scores,
                    training,
                    top_k,
                ),
            )
            for configuration in configurations
        ]
        selected = max(
            scored_configurations,
            key=lambda item: (
                item[1]["map_at_10"],
                item[1]["recall_at_100"],
                item[0].name,
            ),
        )[0]
        selected_names.append(selected.name)
        oof_scores[heldout] = selected.scores[heldout]

    counts = Counter(selected_names)
    final_name = max(
        counts,
        key=lambda name: (
            counts[name],
            fixed_lookup[name]["cv_mean_map_at_10"],
            fixed_lookup[name]["recall_at_100"],
            name,
        ),
    )
    final_configuration = next(
        configuration
        for configuration in configurations
        if configuration.name == final_name
    )
    return OOFSelection(
        oof_scores=oof_scores,
        final_configuration=final_configuration,
        selected_by_fold=selected_names,
        oof_metrics=metrics_for_scores(
            records,
            article_ids,
            oof_scores,
            top_k,
        ),
        fixed_results=fixed_results,
    )


def metrics_for_scores(
    records: Sequence[QueryRecord],
    article_ids: list[str],
    scores: np.ndarray,
    top_k: int,
) -> dict[str, Any]:
    return calculate_metrics(
        records,
        predictions_from_scores(records, article_ids, scores, top_k),
    )


def metrics_for_indices(
    records: Sequence[QueryRecord],
    article_ids: list[str],
    scores: np.ndarray,
    indices: np.ndarray,
    top_k: int,
) -> dict[str, Any]:
    subset_records = [records[int(index)] for index in indices]
    subset_scores = scores[indices]
    return metrics_for_scores(
        subset_records,
        article_ids,
        subset_scores,
        top_k,
    )


def predictions_from_scores(
    records: Sequence[QueryRecord],
    article_ids: list[str],
    scores: np.ndarray,
    top_k: int,
) -> dict[int, list[str]]:
    orders = np.argsort(-scores, axis=1, kind="stable")[:, :top_k]
    predictions: dict[int, list[str]] = {}
    for query_index, record in enumerate(records):
        predictions[record.query_id] = [
            article_ids[int(index)] for index in orders[query_index]
        ]
    return predictions

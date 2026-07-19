from __future__ import annotations

from typing import Mapping

import numpy as np
import pandas as pd

from src.ensemble.score_normalization import normalize_long_scores


PAIR_COLUMNS = ("query_id", "article_id")


def ensemble_model_scores(
    frame: pd.DataFrame,
    *,
    method: str,
    softmax_temperature: float = 1.0,
    weights: Mapping[str, float] | None = None,
    weight_column: str | None = None,
) -> pd.DataFrame:
    validate_model_scores(frame)
    base_columns = [
        "query_id",
        "article_id",
        *(
            ["label"]
            if "label" in frame.columns
            else []
        ),
        *(
            ["fold_id"]
            if "fold_id" in frame.columns
            else []
        ),
    ]
    base = frame[base_columns].drop_duplicates(
        ["query_id", "article_id"]
    )
    if method == "mean_raw":
        scores = aggregate_mean(frame, "raw_score")
    elif method in {
        "mean_min_max",
        "mean_z_score",
        "mean_rank_percentile",
        "mean_softmax",
    }:
        normalization = method.removeprefix("mean_")
        normalized = normalize_long_scores(
            frame,
            method=normalization,
            temperature=softmax_temperature,
        )
        scores = aggregate_mean(normalized, "normalized_score")
    elif method == "mean_rank":
        scores = aggregate_rank(frame, median=False)
    elif method == "median_rank":
        scores = aggregate_rank(frame, median=True)
    elif method == "reciprocal_rank":
        ranked = add_model_ranks(frame)
        ranked["_value"] = 1.0 / (60.0 + ranked["_model_rank"])
        scores = aggregate_mean(ranked, "_value")
    elif method == "validation_weighted_z_score":
        normalized = normalize_long_scores(
            frame, method="z_score"
        )
        if weight_column is None:
            raise ValueError("weight_column is required")
        scores = aggregate_weighted(
            normalized,
            "normalized_score",
            weight_column=weight_column,
        )
    elif method == "optimized_seed_z_score":
        normalized = normalize_long_scores(
            frame, method="z_score"
        )
        seed_scores = (
            normalized.groupby(
                ["query_id", "article_id", "seed"],
                as_index=False,
            )["normalized_score"]
            .mean()
        )
        if weights is None:
            raise ValueError("weights are required")
        seed_scores["_weight"] = seed_scores["seed"].map(
            {int(key): value for key, value in weights.items()}
        ).fillna(0.0)
        scores = aggregate_weighted(
            seed_scores,
            "normalized_score",
            weight_column="_weight",
        )
    elif method == "blend_z_rank_rr":
        z_score = ensemble_model_scores(
            frame, method="mean_z_score"
        ).rename(columns={"score": "_z"})
        rank = ensemble_model_scores(
            frame, method="mean_rank_percentile"
        ).rename(columns={"score": "_rank"})
        reciprocal = ensemble_model_scores(
            frame, method="reciprocal_rank"
        ).rename(columns={"score": "_rr"})
        scores = (
            z_score.merge(rank, on=list(PAIR_COLUMNS))
            .merge(reciprocal, on=list(PAIR_COLUMNS))
        )
        scores["score"] = (
            0.50 * query_min_max(scores, "_z")
            + 0.30 * query_min_max(scores, "_rank")
            + 0.20 * query_min_max(scores, "_rr")
        )
        scores = scores[[*PAIR_COLUMNS, "score"]]
    else:
        raise ValueError(f"Unknown ensemble method: {method}")
    output = base.merge(
        scores,
        on=list(PAIR_COLUMNS),
        how="inner",
        validate="one_to_one",
    )
    output["rank"] = output.groupby("query_id")["score"].rank(
        method="first", ascending=False
    ).astype(np.int32)
    return output


def aggregate_mean(
    frame: pd.DataFrame, score_column: str
) -> pd.DataFrame:
    return (
        frame.groupby(list(PAIR_COLUMNS), as_index=False)[score_column]
        .mean()
        .rename(columns={score_column: "score"})
    )


def aggregate_weighted(
    frame: pd.DataFrame,
    score_column: str,
    *,
    weight_column: str,
) -> pd.DataFrame:
    values = frame.copy()
    values["_weighted"] = (
        values[score_column].astype(float)
        * values[weight_column].astype(float)
    )
    grouped = values.groupby(list(PAIR_COLUMNS), as_index=False).agg(
        weighted_sum=("_weighted", "sum"),
        weight_sum=(weight_column, "sum"),
    )
    grouped["score"] = grouped["weighted_sum"] / grouped[
        "weight_sum"
    ].clip(lower=1e-12)
    return grouped[[*PAIR_COLUMNS, "score"]]


def aggregate_rank(
    frame: pd.DataFrame, *, median: bool
) -> pd.DataFrame:
    ranked = add_model_ranks(frame)
    aggregation = "median" if median else "mean"
    output = (
        ranked.groupby(list(PAIR_COLUMNS), as_index=False)[
            "_model_rank"
        ]
        .agg(aggregation)
        .rename(columns={"_model_rank": "_rank_value"})
    )
    output["score"] = -output["_rank_value"]
    return output[[*PAIR_COLUMNS, "score"]]


def add_model_ranks(frame: pd.DataFrame) -> pd.DataFrame:
    ranked = frame.copy()
    ranked["_model_rank"] = ranked.groupby(
        ["model_id", "query_id"]
    )["raw_score"].rank(method="average", ascending=False)
    return ranked


def query_min_max(frame: pd.DataFrame, column: str) -> pd.Series:
    minimum = frame.groupby("query_id")[column].transform("min")
    maximum = frame.groupby("query_id")[column].transform("max")
    span = maximum - minimum
    return ((frame[column] - minimum) / span.where(span > 1e-12, 1.0))


def validate_model_scores(frame: pd.DataFrame) -> None:
    required = {
        "query_id",
        "article_id",
        "model_id",
        "seed",
        "raw_score",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing model score columns: {sorted(missing)}")
    if frame["raw_score"].isna().any():
        raise ValueError("Model scores contain NaN")
    duplicates = frame.duplicated(
        ["query_id", "article_id", "model_id"]
    )
    if duplicates.any():
        raise ValueError("Duplicate pair/model scores")


def validate_oof_coverage(
    frame: pd.DataFrame,
    *,
    seeds: list[int],
) -> bool:
    validate_model_scores(frame)
    expected_seeds = set(map(int, seeds))
    for query_id, values in frame.groupby("query_id", sort=False):
        folds = set(values["fold_id"].astype(int))
        if len(folds) != 1:
            raise AssertionError(
                f"Query {query_id} appears in multiple validation folds"
            )
        fold = next(iter(folds))
        if set(values["seed"].astype(int)) != expected_seeds:
            raise AssertionError(
                f"Query {query_id} does not contain every seed"
            )
        expected_suffix = f"_fold_{fold}"
        if not all(
            str(model_id).endswith(expected_suffix)
            for model_id in values["model_id"].unique()
        ):
            raise AssertionError(
                f"Query {query_id} contains a non-validation model"
            )
    return True

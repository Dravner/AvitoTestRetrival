from __future__ import annotations

import numpy as np
import pandas as pd


PAIR_KEYS = ["query_id", "article_id"]


def rank_percentile(
    frame: pd.DataFrame,
    *,
    score_column: str = "score",
    output_column: str = "_rank_percentile",
) -> pd.DataFrame:
    values = frame.copy()
    ranks = values.groupby("query_id")[score_column].rank(
        method="average",
        ascending=False,
    )
    counts = values.groupby("query_id")[score_column].transform("size")
    values[output_column] = np.where(
        counts > 1,
        1.0 - (ranks - 1.0) / (counts - 1.0),
        1.0,
    ).astype(np.float32)
    return values


def blend_rankings(
    random_predictions: pd.DataFrame,
    grouped_predictions: pd.DataFrame,
    *,
    grouped_weight: float,
) -> pd.DataFrame:
    if not 0.0 <= grouped_weight <= 1.0:
        raise ValueError("grouped_weight must be in [0, 1]")
    random_values = rank_percentile(random_predictions).rename(
        columns={"_rank_percentile": "_random"}
    )
    grouped_values = rank_percentile(grouped_predictions).rename(
        columns={"_rank_percentile": "_grouped"}
    )
    random_columns = [
        *PAIR_KEYS,
        *(["label"] if "label" in random_values else []),
        "_random",
    ]
    grouped_columns = [
        *PAIR_KEYS,
        *(["label"] if "label" in grouped_values else []),
        "_grouped",
    ]
    values = random_values[random_columns].rename(
        columns={"label": "_random_label"}
    ).merge(
        grouped_values[grouped_columns].rename(
            columns={"label": "_grouped_label"}
        ),
        on=PAIR_KEYS,
        how="outer",
        validate="one_to_one",
    )
    values["_random"] = values["_random"].fillna(0.0)
    values["_grouped"] = values["_grouped"].fillna(0.0)
    label_columns = [
        name
        for name in ("_random_label", "_grouped_label")
        if name in values
    ]
    if label_columns:
        values["label"] = (
            values[label_columns]
            .fillna(0)
            .max(axis=1)
            .astype(np.int8)
        )
    values["score"] = (
        (1.0 - grouped_weight) * values["_random"]
        + grouped_weight * values["_grouped"]
    ).astype(np.float32)
    values["rank"] = values.groupby("query_id")["score"].rank(
        method="first",
        ascending=False,
    ).astype(np.int32)
    return values[
        [
            *PAIR_KEYS,
            *(["label"] if "label" in values else []),
            "score",
            "rank",
        ]
    ]

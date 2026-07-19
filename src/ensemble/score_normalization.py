from __future__ import annotations

import numpy as np
import pandas as pd


NORMALIZATION_METHODS = (
    "raw",
    "min_max",
    "z_score",
    "rank_percentile",
    "softmax",
)


def normalize_scores(
    values: np.ndarray,
    method: str,
    *,
    temperature: float = 1.0,
) -> np.ndarray:
    scores = np.asarray(values, dtype=np.float64)
    if scores.size == 0:
        return scores.astype(np.float32)
    if not np.isfinite(scores).all():
        raise ValueError("Scores contain NaN or infinite values")
    if method == "raw":
        normalized = scores
    elif method == "min_max":
        minimum = float(scores.min())
        span = float(scores.max() - minimum)
        normalized = (
            np.zeros_like(scores)
            if span <= 1e-12
            else (scores - minimum) / span
        )
    elif method == "z_score":
        mean = float(scores.mean())
        standard_deviation = float(scores.std())
        normalized = (
            np.zeros_like(scores)
            if standard_deviation <= 1e-12
            else (scores - mean) / standard_deviation
        )
    elif method == "rank_percentile":
        ranks = pd.Series(scores).rank(
            method="average", ascending=False
        ).to_numpy(dtype=np.float64)
        normalized = (
            np.ones_like(scores)
            if scores.size == 1
            else 1.0 - (ranks - 1.0) / (scores.size - 1.0)
        )
    elif method == "softmax":
        if temperature <= 0:
            raise ValueError("Softmax temperature must be positive")
        shifted = (scores - float(scores.max())) / temperature
        exponent = np.exp(np.clip(shifted, -60.0, 60.0))
        normalized = exponent / max(float(exponent.sum()), 1e-12)
    else:
        raise ValueError(f"Unknown normalization method: {method}")
    return normalized.astype(np.float32)


def normalize_long_scores(
    frame: pd.DataFrame,
    *,
    method: str,
    score_column: str = "raw_score",
    model_column: str = "model_id",
    query_column: str = "query_id",
    output_column: str = "normalized_score",
    temperature: float = 1.0,
) -> pd.DataFrame:
    result = frame.copy()
    result[output_column] = (
        result.groupby(
            [model_column, query_column],
            sort=False,
        )[score_column]
        .transform(
            lambda values: normalize_scores(
                values.to_numpy(),
                method,
                temperature=temperature,
            )
        )
        .astype(np.float32)
    )
    return result


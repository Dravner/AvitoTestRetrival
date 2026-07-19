from __future__ import annotations

import numpy as np


def rank_rows(scores: np.ndarray) -> np.ndarray:
    ranks = np.empty(scores.shape, dtype=np.int32)
    for query_index in range(scores.shape[0]):
        order = np.argsort(-scores[query_index], kind="stable")
        ranks[query_index, order] = np.arange(
            1,
            scores.shape[1] + 1,
            dtype=np.int32,
        )
    return ranks


def linear_combination(
    feature_arrays: dict[str, np.ndarray],
    weights: dict[str, float],
) -> np.ndarray:
    first = next(iter(feature_arrays.values()))
    result = np.zeros(first.shape, dtype=np.float32)
    for name, weight in weights.items():
        if name in feature_arrays:
            result += feature_arrays[name] * np.float32(weight)
    return result


def min_max_rows(scores: np.ndarray) -> np.ndarray:
    minima = np.min(scores, axis=1, keepdims=True)
    maxima = np.max(scores, axis=1, keepdims=True)
    return np.divide(
        scores - minima,
        maxima - minima,
        out=np.zeros_like(scores, dtype=np.float32),
        where=maxima > minima,
    )


def z_score_rows(scores: np.ndarray) -> np.ndarray:
    means = np.mean(scores, axis=1, keepdims=True)
    stds = np.std(scores, axis=1, keepdims=True)
    return np.divide(
        scores - means,
        stds,
        out=np.zeros_like(scores, dtype=np.float32),
        where=stds > 0,
    )


def rank_normalize_rows(scores: np.ndarray) -> np.ndarray:
    ranks = rank_rows(scores)
    denominator = max(1, scores.shape[1] - 1)
    return (1.0 - (ranks - 1) / denominator).astype(np.float32)


def reciprocal_rank_rows(scores: np.ndarray, constant: int) -> np.ndarray:
    return (1.0 / (constant + rank_rows(scores))).astype(np.float32)


def normalize_for_fusion(
    scores: np.ndarray,
    method: str,
    reciprocal_rank_constant: int,
) -> np.ndarray:
    if method == "min_max":
        return min_max_rows(scores)
    if method == "z_score":
        return z_score_rows(scores)
    if method == "rank_normalization":
        return rank_normalize_rows(scores)
    if method == "reciprocal_rank":
        return reciprocal_rank_rows(scores, reciprocal_rank_constant)
    raise ValueError(f"Unknown fusion normalization: {method}")


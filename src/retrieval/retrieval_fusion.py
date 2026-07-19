from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from src.retrieval.article_score_aggregation import linear_score
from src.retrieval.bm25_plus import BM25PlusRetriever
from src.retrieval.evaluation import QueryRecord


def load_bm25_score_batch(
    records: Sequence[QueryRecord],
    article_ids: list[str],
    index_dir: str | Path,
    best_config_path: str | Path,
) -> tuple[np.ndarray, dict[str, np.ndarray], list[list[list[str]]]]:
    with Path(best_config_path).open("r", encoding="utf-8") as stream:
        best: dict[str, Any] = json.load(stream)
    retriever = BM25PlusRetriever.load(
        Path(index_dir) / f"{best['tokenizer']}.pkl"
    )
    retriever.use_bm25_plus = str(best["scoring"]).startswith("bm25_plus")
    retriever.delta_override = best.get("delta")
    article_position = {
        article_id: index for index, article_id in enumerate(article_ids)
    }

    feature_arrays: dict[str, np.ndarray] = {}
    scores = np.zeros((len(records), len(article_ids)), dtype=np.float32)
    best_chunk_ids: list[list[list[str]]] = [
        [[] for _ in article_ids] for _ in records
    ]
    for query_index, record in enumerate(records):
        features, chunks = retriever.extract_features(record.query_text)
        if not feature_arrays and features:
            first_features = next(iter(features.values()))
            feature_arrays = {
                f"bm25_{name}" if not name.startswith("bm25_") else name: np.zeros(
                    (len(records), len(article_ids)),
                    dtype=np.float32
                    if isinstance(value, float)
                    else np.int32,
                )
                for name, value in first_features.items()
            }
        for article_id, values in features.items():
            position = article_position[article_id]
            scores[query_index, position] = linear_score(
                values,
                best["weights"],
            )
            best_chunk_ids[query_index][position] = list(
                chunks.get(article_id, [])
            )
            for name, value in values.items():
                output_name = (
                    f"bm25_{name}" if not name.startswith("bm25_") else name
                )
                feature_arrays[output_name][query_index, position] = value

    feature_arrays["bm25_combined_score"] = scores
    feature_arrays["bm25_combined_rank"] = rank_rows(scores)
    return scores, feature_arrays, best_chunk_ids


def normalize_score_rows(scores: np.ndarray) -> np.ndarray:
    maxima = np.max(scores, axis=1, keepdims=True)
    return np.divide(
        scores,
        maxima,
        out=np.zeros_like(scores, dtype=np.float32),
        where=maxima > 0,
    )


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


def score_fusion(
    bm25_scores: np.ndarray,
    char_scores: np.ndarray,
    char_weight: float,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    bm25_normalized = normalize_score_rows(bm25_scores)
    char_normalized = normalize_score_rows(char_scores)
    fused = (
        np.float32(1.0 - char_weight) * bm25_normalized
        + np.float32(char_weight) * char_normalized
    )
    return fused, {
        "bm25_normalized_score": bm25_normalized,
        "char_normalized_score": char_normalized,
        "fusion_score": fused,
        "fusion_rank": rank_rows(fused),
    }


def rank_fusion(
    bm25_scores: np.ndarray,
    char_scores: np.ndarray,
    char_weight: float,
    rank_constant: int,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    bm25_ranks = rank_rows(bm25_scores)
    char_ranks = rank_rows(char_scores)
    bm25_reciprocal = 1.0 / (rank_constant + bm25_ranks)
    char_reciprocal = 1.0 / (rank_constant + char_ranks)
    fused = (
        np.float32(1.0 - char_weight) * bm25_reciprocal
        + np.float32(char_weight) * char_reciprocal
    ).astype(np.float32)
    return fused, {
        "bm25_fusion_rank": bm25_ranks,
        "char_fusion_rank": char_ranks,
        "bm25_reciprocal_rank_score": bm25_reciprocal.astype(np.float32),
        "char_reciprocal_rank_score": char_reciprocal.astype(np.float32),
        "fusion_score": fused,
        "fusion_rank": rank_rows(fused),
    }


def predictions_from_scores(
    records: Sequence[QueryRecord],
    article_ids: list[str],
    scores: np.ndarray,
    top_k: int,
) -> dict[int, list[str]]:
    predictions: dict[int, list[str]] = {}
    for query_index, record in enumerate(records):
        order = np.argsort(-scores[query_index], kind="stable")[:top_k]
        predictions[record.query_id] = [
            article_ids[int(position)] for position in order
        ]
    return predictions


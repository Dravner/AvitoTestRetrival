from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from src.retrieval.article_score_aggregation import SearchResult
from src.retrieval.dense_score_aggregation import linear_combination, rank_rows


@dataclass(slots=True)
class DenseFeatureBatch:
    article_ids: list[str]
    feature_arrays: dict[str, np.ndarray]
    best_chunk_ids: list[list[list[str]]]

    def scores(self, weights: dict[str, float]) -> np.ndarray:
        return linear_combination(self.feature_arrays, weights)

    def results_from_scores(
        self,
        query_index: int,
        score_matrix: np.ndarray,
        top_k: int,
        extra_feature_arrays: dict[str, np.ndarray] | None = None,
    ) -> list[SearchResult]:
        scores = score_matrix[query_index]
        order = np.argsort(-scores, kind="stable")[:top_k]
        all_features = dict(self.feature_arrays)
        if extra_feature_arrays:
            all_features.update(extra_feature_arrays)
        return [
            SearchResult(
                article_id=self.article_ids[int(article_index)],
                score=float(scores[article_index]),
                rank=rank,
                best_chunk_ids=list(
                    self.best_chunk_ids[query_index][int(article_index)]
                ),
                feature_values={
                    name: _python_number(values[query_index, article_index])
                    for name, values in all_features.items()
                },
            )
            for rank, article_index in enumerate(order, start=1)
        ]


class DenseRetriever:
    """Exact cosine retrieval over normalized title/fulltext/chunk embeddings."""

    def __init__(
        self,
        title_embeddings: np.ndarray,
        fulltext_embeddings: np.ndarray,
        chunk_embeddings: np.ndarray,
        article_ids: Sequence[str],
        chunk_ids: Sequence[str],
        chunk_article_indices: np.ndarray,
        *,
        chunk_score_threshold: float = 0.35,
        weighted_top3_weights: tuple[float, float, float] = (0.6, 0.3, 0.1),
        best_chunk_count: int = 3,
        aggregation_weights: dict[str, float] | None = None,
    ) -> None:
        self.title_embeddings = np.asarray(title_embeddings, dtype=np.float32)
        self.fulltext_embeddings = np.asarray(
            fulltext_embeddings,
            dtype=np.float32,
        )
        self.chunk_embeddings = np.asarray(chunk_embeddings, dtype=np.float32)
        self.article_ids = [str(value) for value in article_ids]
        self.chunk_ids = [str(value) for value in chunk_ids]
        self.chunk_article_indices = np.asarray(
            chunk_article_indices,
            dtype=np.int32,
        )
        self.article_chunk_indices = [
            np.flatnonzero(self.chunk_article_indices == index).astype(np.int32)
            for index in range(len(self.article_ids))
        ]
        self.chunk_score_threshold = chunk_score_threshold
        self.weighted_top3_weights = np.asarray(
            weighted_top3_weights,
            dtype=np.float32,
        )
        self.best_chunk_count = best_chunk_count
        self.aggregation_weights = aggregation_weights or {
            "qwen_title_cosine": 0.10,
            "qwen_chunk_max": 0.70,
            "qwen_chunk_second": 0.15,
            "qwen_chunk_third": 0.05,
        }
        self._validate_shapes()

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int,
    ) -> list[SearchResult]:
        batch = self.batch_features(np.asarray(query_embedding)[None, :])
        scores = batch.scores(self.aggregation_weights)[0]
        order = np.argsort(-scores, kind="stable")[:top_k]
        return [
            SearchResult(
                article_id=self.article_ids[int(article_index)],
                score=float(scores[article_index]),
                rank=rank,
                best_chunk_ids=batch.best_chunk_ids[0][int(article_index)],
                feature_values={
                    name: _python_number(values[0, article_index])
                    for name, values in batch.feature_arrays.items()
                },
            )
            for rank, article_index in enumerate(order, start=1)
        ]

    def batch_features(self, query_embeddings: np.ndarray) -> DenseFeatureBatch:
        queries = np.asarray(query_embeddings, dtype=np.float32)
        title_scores = queries @ self.title_embeddings.T
        fulltext_scores = queries @ self.fulltext_embeddings.T
        chunk_scores = queries @ self.chunk_embeddings.T
        query_count = queries.shape[0]
        article_count = len(self.article_ids)
        arrays: dict[str, np.ndarray] = {
            "qwen_title_cosine": title_scores.astype(np.float32),
            "qwen_fulltext_cosine": fulltext_scores.astype(np.float32),
            "qwen_chunk_max": np.zeros(
                (query_count, article_count), dtype=np.float32
            ),
            "qwen_chunk_second": np.zeros(
                (query_count, article_count), dtype=np.float32
            ),
            "qwen_chunk_third": np.zeros(
                (query_count, article_count), dtype=np.float32
            ),
            "qwen_chunk_mean_top3": np.zeros(
                (query_count, article_count), dtype=np.float32
            ),
            "qwen_chunk_weighted_top3": np.zeros(
                (query_count, article_count), dtype=np.float32
            ),
            "qwen_chunk_margin": np.zeros(
                (query_count, article_count), dtype=np.float32
            ),
            "qwen_chunk_count_above_threshold": np.zeros(
                (query_count, article_count), dtype=np.int32
            ),
        }
        best_chunk_ids = [
            [[] for _ in range(article_count)] for _ in range(query_count)
        ]
        for query_index in range(query_count):
            for article_index, indices in enumerate(self.article_chunk_indices):
                scores = chunk_scores[query_index, indices]
                order = np.argsort(-scores, kind="stable")
                top = scores[order[:3]]
                if top.size == 0:
                    continue
                arrays["qwen_chunk_max"][query_index, article_index] = top[0]
                if top.size > 1:
                    arrays["qwen_chunk_second"][query_index, article_index] = top[1]
                if top.size > 2:
                    arrays["qwen_chunk_third"][query_index, article_index] = top[2]
                arrays["qwen_chunk_mean_top3"][
                    query_index, article_index
                ] = float(np.mean(top))
                weights = self.weighted_top3_weights[: top.size]
                weights = weights / weights.sum()
                arrays["qwen_chunk_weighted_top3"][
                    query_index, article_index
                ] = float(np.dot(top, weights))
                arrays["qwen_chunk_margin"][
                    query_index, article_index
                ] = float(top[0] - (top[1] if top.size > 1 else 0.0))
                arrays["qwen_chunk_count_above_threshold"][
                    query_index, article_index
                ] = int(np.count_nonzero(scores >= self.chunk_score_threshold))
                best_chunk_ids[query_index][article_index] = [
                    self.chunk_ids[int(indices[local_index])]
                    for local_index in order[: self.best_chunk_count]
                ]
        arrays["qwen_title_rank"] = rank_rows(arrays["qwen_title_cosine"])
        arrays["qwen_fulltext_rank"] = rank_rows(
            arrays["qwen_fulltext_cosine"]
        )
        arrays["qwen_chunk_rank"] = rank_rows(arrays["qwen_chunk_max"])
        return DenseFeatureBatch(
            article_ids=list(self.article_ids),
            feature_arrays=arrays,
            best_chunk_ids=best_chunk_ids,
        )

    def _validate_shapes(self) -> None:
        article_count = len(self.article_ids)
        if self.title_embeddings.shape[0] != article_count:
            raise ValueError("Title embedding rows do not match article metadata")
        if self.fulltext_embeddings.shape[0] != article_count:
            raise ValueError("Fulltext embedding rows do not match article metadata")
        if self.chunk_embeddings.shape[0] != len(self.chunk_ids):
            raise ValueError("Chunk embedding rows do not match chunk metadata")
        if self.chunk_article_indices.shape[0] != len(self.chunk_ids):
            raise ValueError("Chunk article mapping does not match chunk metadata")
        dimensions = {
            self.title_embeddings.shape[1],
            self.fulltext_embeddings.shape[1],
            self.chunk_embeddings.shape[1],
        }
        if len(dimensions) != 1:
            raise ValueError("Embedding dimensions do not match")


def _python_number(value: Any) -> float | int:
    if isinstance(value, np.integer):
        return int(value)
    return float(value)

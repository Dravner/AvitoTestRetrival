from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from src.supervised.query_graph import combine_similarities


@dataclass(frozen=True, slots=True)
class KNNConfig:
    name: str
    k: int
    voting: str
    min_similarity: float
    space_weights: dict[str, float]


@dataclass(slots=True)
class KNNScoreBatch:
    article_ids: list[str]
    score: np.ndarray
    max_voter_similarity: np.ndarray
    mean_voter_similarity: np.ndarray
    voter_count: np.ndarray
    nearest_voter_rank: np.ndarray
    space_scores: dict[str, np.ndarray]
    rank: np.ndarray
    global_nearest_similarity: np.ndarray
    article_score_margin: np.ndarray
    known_article: np.ndarray

    def feature_arrays(self) -> dict[str, np.ndarray]:
        values = {
            "knn_article_score": self.score,
            "knn_max_voter_similarity": self.max_voter_similarity,
            "knn_mean_voter_similarity": self.mean_voter_similarity,
            "knn_voter_count": self.voter_count,
            "knn_nearest_voter_rank": self.nearest_voter_rank,
            "knn_combined_score": self.score,
            "knn_rank": self.rank,
            "knn_global_nearest_similarity": self.global_nearest_similarity,
            "knn_article_score_margin": self.article_score_margin,
            "knn_known_article": self.known_article,
        }
        for name, scores in self.space_scores.items():
            values[f"knn_{name}_score"] = scores
        return values


class QueryKNN:
    """Weighted multi-label voting over calibration-query neighbors."""

    def __init__(
        self,
        article_ids: Sequence[str],
        config: KNNConfig,
    ) -> None:
        self.article_ids = [str(value) for value in article_ids]
        self.config = config
        self.label_matrix = np.empty((0, len(self.article_ids)), dtype=np.float32)
        self.known_article = np.zeros(len(self.article_ids), dtype=np.bool_)
        self.training_query_ids: tuple[int, ...] = ()

    def fit(
        self,
        labels: Sequence[Sequence[str]],
        *,
        query_ids: Sequence[int],
    ) -> "QueryKNN":
        article_position = {
            article_id: index
            for index, article_id in enumerate(self.article_ids)
        }
        matrix = np.zeros(
            (len(labels), len(self.article_ids)), dtype=np.float32
        )
        for row, row_labels in enumerate(labels):
            for article_id in row_labels:
                position = article_position.get(str(article_id))
                if position is not None:
                    matrix[row, position] = 1.0
        self.label_matrix = matrix
        self.known_article = np.any(matrix > 0, axis=0)
        self.training_query_ids = tuple(int(value) for value in query_ids)
        return self

    def score(
        self,
        similarities: Mapping[str, np.ndarray],
    ) -> KNNScoreBatch:
        if self.label_matrix.shape[0] == 0:
            raise RuntimeError("kNN model is not fitted")
        combined = combine_similarities(
            similarities, self.config.space_weights
        )
        combined_score, diagnostics = self._vote(combined)
        space_scores = {
            name: self._vote(values)[0]
            for name, values in similarities.items()
        }
        rank = _rank_rows(combined_score)
        global_similarity = np.max(combined, axis=1, keepdims=True)
        global_similarity = np.broadcast_to(
            global_similarity, combined_score.shape
        ).copy()
        ordered_articles = np.sort(
            combined_score, axis=1
        )[:, ::-1]
        margin_values = (
            ordered_articles[:, :1] - ordered_articles[:, 1:2]
            if combined_score.shape[1] > 1
            else ordered_articles[:, :1]
        )
        margin = np.broadcast_to(
            margin_values, combined_score.shape
        ).copy()
        known = np.broadcast_to(
            self.known_article[None, :], combined_score.shape
        ).copy()
        return KNNScoreBatch(
            article_ids=list(self.article_ids),
            score=combined_score,
            max_voter_similarity=diagnostics["max_similarity"],
            mean_voter_similarity=diagnostics["mean_similarity"],
            voter_count=diagnostics["count"],
            nearest_voter_rank=diagnostics["nearest_rank"],
            space_scores=space_scores,
            rank=rank,
            global_nearest_similarity=global_similarity,
            article_score_margin=margin,
            known_article=known,
        )

    def _vote(
        self,
        similarities: np.ndarray,
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        query_count, train_count = similarities.shape
        k = min(self.config.k, train_count)
        order = np.argsort(-similarities, axis=1, kind="stable")[:, :k]
        neighbor_similarities = np.take_along_axis(
            similarities, order, axis=1
        )
        accepted = (
            neighbor_similarities >= self.config.min_similarity
        )
        weights = self._neighbor_weights(
            neighbor_similarities, accepted
        )
        scores = np.zeros(
            (query_count, len(self.article_ids)), dtype=np.float32
        )
        maximum = np.zeros_like(scores)
        similarity_sum = np.zeros_like(scores)
        counts = np.zeros(scores.shape, dtype=np.int16)
        nearest_rank = np.zeros(scores.shape, dtype=np.int16)
        for query_index in range(query_count):
            for local_rank in range(k):
                if not accepted[query_index, local_rank]:
                    continue
                neighbor = int(order[query_index, local_rank])
                labels = np.flatnonzero(self.label_matrix[neighbor] > 0)
                if labels.size == 0:
                    continue
                similarity = float(
                    neighbor_similarities[query_index, local_rank]
                )
                scores[query_index, labels] += weights[
                    query_index, local_rank
                ]
                maximum[query_index, labels] = np.maximum(
                    maximum[query_index, labels], similarity
                )
                similarity_sum[query_index, labels] += similarity
                counts[query_index, labels] += 1
                unset = nearest_rank[query_index, labels] == 0
                nearest_rank[
                    query_index, labels[unset]
                ] = local_rank + 1
        means = np.divide(
            similarity_sum,
            counts,
            out=np.zeros_like(similarity_sum),
            where=counts > 0,
        )
        return scores, {
            "max_similarity": maximum,
            "mean_similarity": means,
            "count": counts,
            "nearest_rank": nearest_rank,
        }

    def _neighbor_weights(
        self,
        similarities: np.ndarray,
        accepted: np.ndarray,
    ) -> np.ndarray:
        clipped = np.maximum(similarities, 0.0)
        if self.config.voting == "uniform":
            weights = np.ones_like(clipped, dtype=np.float32)
        elif self.config.voting == "similarity":
            weights = clipped
        elif self.config.voting == "similarity_squared":
            weights = clipped**2
        elif self.config.voting == "rank_discount":
            ranks = np.arange(
                1, clipped.shape[1] + 1, dtype=np.float32
            )
            weights = clipped / np.log2(ranks[None, :] + 1.0)
        else:
            raise ValueError(f"Unknown kNN voting: {self.config.voting}")
        return np.where(accepted, weights, 0.0).astype(np.float32)


def _rank_rows(scores: np.ndarray) -> np.ndarray:
    order = np.argsort(-scores, axis=1, kind="stable")
    ranks = np.empty(scores.shape, dtype=np.int32)
    rows = np.arange(scores.shape[0])[:, None]
    ranks[rows, order] = np.arange(1, scores.shape[1] + 1)
    return ranks

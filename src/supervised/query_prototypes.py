from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize


Matrix = np.ndarray | sparse.spmatrix


@dataclass(frozen=True, slots=True)
class PrototypeConfig:
    name: str
    multiple: bool
    weighting: str
    aggregation: str
    frequency_prior_exponent: float = 0.0
    softmax_temperature: float = 0.08


@dataclass(slots=True)
class PrototypeScoreBatch:
    article_ids: list[str]
    score: np.ndarray
    max_similarity: np.ndarray
    top2_mean: np.ndarray
    nearest_prototype: np.ndarray
    prototype_margin: np.ndarray
    rank: np.ndarray
    train_frequency: np.ndarray
    prototype_count: np.ndarray
    global_similarity: np.ndarray

    def feature_arrays(self, prefix: str) -> dict[str, np.ndarray]:
        return {
            f"{prefix}_score": self.score,
            f"{prefix}_max_similarity": self.max_similarity,
            f"{prefix}_top2_mean": self.top2_mean,
            f"{prefix}_nearest_prototype": self.nearest_prototype,
            f"{prefix}_prototype_margin": self.prototype_margin,
            f"{prefix}_rank": self.rank,
            f"{prefix}_train_frequency": self.train_frequency,
            f"{prefix}_prototype_count": self.prototype_count,
            f"{prefix}_global_similarity": self.global_similarity,
        }


class ArticlePrototypeModel:
    """Per-article normalized centroids and optional spherical prototypes."""

    def __init__(
        self,
        article_ids: Sequence[str],
        config: PrototypeConfig,
        *,
        random_state: int = 42,
        prototype_thresholds: tuple[int, int, int] = (4, 12, 30),
        max_prototypes: int = 4,
    ) -> None:
        self.article_ids = [str(value) for value in article_ids]
        self.config = config
        self.random_state = random_state
        self.prototype_thresholds = prototype_thresholds
        self.max_prototypes = max_prototypes
        self.prototype_matrix: Matrix | None = None
        self.global_centroid_matrix: Matrix | None = None
        self.prototype_article_indices = np.empty(0, dtype=np.int32)
        self.prototype_local_indices = np.empty(0, dtype=np.int16)
        self.train_frequency = np.zeros(len(self.article_ids), dtype=np.int32)
        self.prototype_count = np.zeros(len(self.article_ids), dtype=np.int16)
        self.training_query_ids: tuple[int, ...] = ()

    def fit(
        self,
        query_matrix: Matrix,
        labels: Sequence[Sequence[str]],
        *,
        query_ids: Sequence[int],
    ) -> "ArticlePrototypeModel":
        if query_matrix.shape[0] != len(labels):
            raise ValueError("Query matrix and labels have different row counts")
        article_position = {
            article_id: index
            for index, article_id in enumerate(self.article_ids)
        }
        rows_by_article: list[list[int]] = [
            [] for _ in self.article_ids
        ]
        for row, row_labels in enumerate(labels):
            for article_id in row_labels:
                if article_id in article_position:
                    rows_by_article[article_position[article_id]].append(row)
        label_counts = np.asarray(
            [max(1, len(row_labels)) for row_labels in labels],
            dtype=np.float32,
        )
        prototypes: list[Matrix] = []
        globals_: list[Matrix] = []
        prototype_articles: list[int] = []
        prototype_locals: list[int] = []
        for article_index, row_indices in enumerate(rows_by_article):
            frequency = len(row_indices)
            self.train_frequency[article_index] = frequency
            if not row_indices:
                globals_.append(_zero_row(query_matrix.shape[1], query_matrix))
                continue
            subset = query_matrix[row_indices]
            weights = self._sample_weights(label_counts[row_indices])
            global_centroid = _weighted_normalized_mean(subset, weights)
            globals_.append(global_centroid)
            count = self._prototype_count(frequency)
            self.prototype_count[article_index] = count
            if count == 1:
                article_prototypes = [global_centroid]
            else:
                article_prototypes = self._cluster_centroids(
                    subset,
                    weights,
                    count,
                )
            for local_index, centroid in enumerate(article_prototypes):
                prototypes.append(centroid)
                prototype_articles.append(article_index)
                prototype_locals.append(local_index)
        self.prototype_matrix = _stack_rows(prototypes, query_matrix)
        self.global_centroid_matrix = _stack_rows(globals_, query_matrix)
        self.prototype_article_indices = np.asarray(
            prototype_articles, dtype=np.int32
        )
        self.prototype_local_indices = np.asarray(
            prototype_locals, dtype=np.int16
        )
        self.training_query_ids = tuple(int(value) for value in query_ids)
        return self

    def score(self, query_matrix: Matrix) -> PrototypeScoreBatch:
        if self.prototype_matrix is None or self.global_centroid_matrix is None:
            raise RuntimeError("Prototype model is not fitted")
        query_count = query_matrix.shape[0]
        article_count = len(self.article_ids)
        prototype_scores = _cosine_matrix(query_matrix, self.prototype_matrix)
        global_scores = _cosine_matrix(
            query_matrix, self.global_centroid_matrix
        )
        maximum = np.full(
            (query_count, article_count), -1.0, dtype=np.float32
        )
        top2 = np.full_like(maximum, -1.0)
        nearest = np.full(
            (query_count, article_count), -1, dtype=np.int16
        )
        margin = np.zeros_like(maximum)
        for article_index in range(article_count):
            positions = np.flatnonzero(
                self.prototype_article_indices == article_index
            )
            if positions.size == 0:
                continue
            values = prototype_scores[:, positions]
            order = np.argsort(-values, axis=1, kind="stable")
            best = np.take_along_axis(values, order[:, :1], axis=1)[:, 0]
            maximum[:, article_index] = best
            nearest[:, article_index] = self.prototype_local_indices[
                positions[order[:, 0]]
            ]
            if positions.size > 1:
                second = np.take_along_axis(
                    values, order[:, 1:2], axis=1
                )[:, 0]
                top2[:, article_index] = (best + second) / 2.0
                margin[:, article_index] = best - second
            else:
                top2[:, article_index] = best
                margin[:, article_index] = 0.0
        score = self._aggregate(prototype_scores, maximum, top2)
        if self.config.frequency_prior_exponent:
            prior = np.ones(article_count, dtype=np.float32)
            observed = self.train_frequency > 0
            prior[observed] = np.power(
                self.train_frequency[observed].astype(np.float32),
                -self.config.frequency_prior_exponent,
            )
            score *= prior[None, :]
        rank = _rank_rows(score)
        return PrototypeScoreBatch(
            article_ids=list(self.article_ids),
            score=score,
            max_similarity=maximum,
            top2_mean=top2,
            nearest_prototype=nearest,
            prototype_margin=margin,
            rank=rank,
            train_frequency=np.broadcast_to(
                self.train_frequency[None, :],
                (query_count, article_count),
            ).copy(),
            prototype_count=np.broadcast_to(
                self.prototype_count[None, :],
                (query_count, article_count),
            ).copy(),
            global_similarity=global_scores,
        )

    def _sample_weights(self, label_counts: np.ndarray) -> np.ndarray:
        if self.config.weighting == "none":
            return np.ones_like(label_counts, dtype=np.float32)
        if self.config.weighting in {
            "inverse_labels",
            "inverse_labels_frequency",
        }:
            return 1.0 / label_counts
        raise ValueError(f"Unknown weighting: {self.config.weighting}")

    def _prototype_count(self, frequency: int) -> int:
        if not self.config.multiple:
            return 1
        first, second, third = self.prototype_thresholds
        count = (
            1
            if frequency < first
            else 2
            if frequency < second
            else 3
            if frequency < third
            else 4
        )
        return min(count, self.max_prototypes, frequency)

    def _cluster_centroids(
        self,
        subset: Matrix,
        weights: np.ndarray,
        count: int,
    ) -> list[Matrix]:
        estimator = KMeans(
            n_clusters=count,
            random_state=self.random_state,
            n_init=10,
            algorithm="lloyd",
        )
        assignments = estimator.fit_predict(subset, sample_weight=weights)
        return [
            _weighted_normalized_mean(
                subset[np.flatnonzero(assignments == cluster)],
                weights[np.flatnonzero(assignments == cluster)],
            )
            for cluster in range(count)
        ]

    def _aggregate(
        self,
        prototype_scores: np.ndarray,
        maximum: np.ndarray,
        top2: np.ndarray,
    ) -> np.ndarray:
        if self.config.aggregation == "max":
            return maximum.copy()
        if self.config.aggregation == "top2":
            return top2.copy()
        if self.config.aggregation != "softmax":
            raise ValueError(
                f"Unknown prototype aggregation: {self.config.aggregation}"
            )
        result = np.full_like(maximum, -1.0)
        temperature = self.config.softmax_temperature
        for article_index in range(len(self.article_ids)):
            positions = np.flatnonzero(
                self.prototype_article_indices == article_index
            )
            if positions.size == 0:
                continue
            values = prototype_scores[:, positions]
            shifted = values - np.max(values, axis=1, keepdims=True)
            weights = np.exp(shifted / temperature)
            weights /= np.sum(weights, axis=1, keepdims=True)
            result[:, article_index] = np.sum(weights * values, axis=1)
        return result


def _weighted_normalized_mean(
    matrix: Matrix,
    weights: np.ndarray,
) -> Matrix:
    if sparse.issparse(matrix):
        weighted = matrix.multiply(weights[:, None])
        row = sparse.csr_matrix(weighted.sum(axis=0) / weights.sum())
        return normalize(row, norm="l2", copy=False)
    row = np.average(
        np.asarray(matrix, dtype=np.float32),
        axis=0,
        weights=weights,
    )[None, :]
    norm = np.linalg.vector_norm(row, axis=1, keepdims=True)
    return np.divide(
        row,
        norm,
        out=np.zeros_like(row, dtype=np.float32),
        where=norm > 0,
    )


def _zero_row(dimension: int, reference: Matrix) -> Matrix:
    if sparse.issparse(reference):
        return sparse.csr_matrix((1, dimension), dtype=np.float32)
    return np.zeros((1, dimension), dtype=np.float32)


def _stack_rows(rows: list[Matrix], reference: Matrix) -> Matrix:
    if sparse.issparse(reference):
        return sparse.vstack(rows, format="csr", dtype=np.float32)
    return np.vstack(rows).astype(np.float32, copy=False)


def _cosine_matrix(left: Matrix, right: Matrix) -> np.ndarray:
    values = left @ right.T
    if sparse.issparse(values):
        return values.toarray().astype(np.float32, copy=False)
    return np.asarray(values, dtype=np.float32)


def _rank_rows(scores: np.ndarray) -> np.ndarray:
    order = np.argsort(-scores, axis=1, kind="stable")
    ranks = np.empty(scores.shape, dtype=np.int32)
    rows = np.arange(scores.shape[0])[:, None]
    ranks[rows, order] = np.arange(1, scores.shape[1] + 1)
    return ranks

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pyarrow.parquet as pq

from src.retrieval.evaluation import QueryRecord
from src.supervised.article_centroids import (
    VectorizerConfig,
    build_query_vectorizer,
    fit_transform_queries,
)
from src.supervised.query_graph import cosine_similarity_matrix


def load_article_ids(path: str) -> list[str]:
    return [
        str(value)
        for value in pq.read_table(path, columns=["article_id"])[
            "article_id"
        ].to_pylist()
    ]


def load_fold_ids(
    path: str,
    records: Sequence[QueryRecord],
    column: str,
) -> np.ndarray:
    table = pq.read_table(path, columns=["query_id", column])
    lookup = {
        int(query_id): int(fold)
        for query_id, fold in zip(
            table["query_id"].to_pylist(),
            table[column].to_pylist(),
            strict=True,
        )
    }
    return np.asarray(
        [lookup[record.query_id] for record in records], dtype=np.int16
    )


def representation_config(
    raw: dict[str, Any],
) -> VectorizerConfig:
    return VectorizerConfig(
        analyzer=str(raw["analyzer"]),
        ngram_range=tuple(int(value) for value in raw["ngram_range"]),
        min_df=int(raw["min_df"]),
        max_features=(
            None
            if raw.get("max_features") is None
            else int(raw["max_features"])
        ),
        sublinear_tf=bool(raw["sublinear_tf"]),
    )


def fold_similarity_matrices(
    training: Sequence[QueryRecord],
    targets: Sequence[QueryRecord],
    qwen_training: np.ndarray,
    qwen_targets: np.ndarray,
    representations: dict[str, Any],
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    similarities = {
        "qwen": cosine_similarity_matrix(qwen_targets, qwen_training)
    }
    vectorizers: dict[str, Any] = {"qwen": None}
    for name in ("char", "word"):
        vectorizer, training_matrix, target_matrix = fit_transform_queries(
            [record.query_text for record in training],
            [record.query_text for record in targets],
            representation_config(representations[name]),
        )
        similarities[name] = cosine_similarity_matrix(
            target_matrix, training_matrix
        )
        vectorizers[name] = vectorizer
    return similarities, vectorizers


def transductive_similarity_matrices(
    records: Sequence[QueryRecord],
    qwen_embeddings: np.ndarray,
    representations: dict[str, Any],
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    similarities = {
        "qwen": cosine_similarity_matrix(qwen_embeddings, qwen_embeddings)
    }
    vectorizers: dict[str, Any] = {"qwen": None}
    texts = [record.query_text for record in records]
    for name in ("char", "word"):
        vectorizer = build_query_vectorizer(
            representation_config(representations[name])
        )
        matrix = vectorizer.fit_transform(texts).astype(np.float32)
        similarities[name] = cosine_similarity_matrix(matrix, matrix)
        vectorizers[name] = vectorizer
    return similarities, vectorizers


def label_matrix(
    records: Sequence[QueryRecord],
    article_ids: Sequence[str],
    labeled_mask: np.ndarray,
) -> np.ndarray:
    article_position = {
        str(article_id): index
        for index, article_id in enumerate(article_ids)
    }
    labels = np.zeros(
        (len(records), len(article_ids)), dtype=np.float32
    )
    for row, record in enumerate(records):
        if not labeled_mask[row]:
            continue
        for article_id in record.ground_truth:
            position = article_position.get(str(article_id))
            if position is not None:
                labels[row, position] = 1.0
    return labels

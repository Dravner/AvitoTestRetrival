from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from src.retrieval.evaluation import QueryRecord


def write_query_article_features(
    path: str,
    records: Sequence[QueryRecord],
    article_ids: Sequence[str],
    features: dict[str, np.ndarray],
    *,
    fold_ids: np.ndarray | None = None,
) -> None:
    query_count = len(records)
    article_count = len(article_ids)
    expected_shape = (query_count, article_count)
    for name, values in features.items():
        if values.shape != expected_shape:
            raise ValueError(
                f"Feature {name} has shape {values.shape}, expected {expected_shape}"
            )
    query_ids = np.repeat(
        np.asarray([record.query_id for record in records], dtype=np.int32),
        article_count,
    )
    article_values = np.tile(
        np.asarray(article_ids, dtype=object), query_count
    )
    article_position = {
        str(article_id): index
        for index, article_id in enumerate(article_ids)
    }
    relevant = np.zeros(query_count * article_count, dtype=np.bool_)
    for query_index, record in enumerate(records):
        for article_id in record.ground_truth:
            position = article_position.get(str(article_id))
            if position is not None:
                relevant[query_index * article_count + position] = True
    columns: dict[str, Any] = {
        "query_id": query_ids,
        "article_id": article_values,
        "is_relevant": relevant,
    }
    if fold_ids is not None:
        columns["fold_id"] = np.repeat(fold_ids, article_count)
    for name, values in features.items():
        columns[name] = values.reshape(-1)
    table = pa.Table.from_pydict(columns)
    target = str(path)
    temporary = target + ".tmp"
    pq.write_table(table, temporary, compression="zstd")
    import os

    os.replace(temporary, target)

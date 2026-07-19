from __future__ import annotations

from typing import Mapping

import numpy as np
from scipy import sparse

from src.supervised.query_prototypes import Matrix


def cosine_similarity_matrix(left: Matrix, right: Matrix) -> np.ndarray:
    values = left @ right.T
    if sparse.issparse(values):
        return values.toarray().astype(np.float32, copy=False)
    return np.asarray(values, dtype=np.float32)


def combine_similarities(
    similarities: Mapping[str, np.ndarray],
    weights: Mapping[str, float],
    *,
    clip_nonnegative: bool = True,
) -> np.ndarray:
    first = next(iter(similarities.values()))
    result = np.zeros(first.shape, dtype=np.float32)
    total_weight = 0.0
    for name, weight in weights.items():
        if name not in similarities or weight <= 0:
            continue
        values = similarities[name]
        if clip_nonnegative:
            values = np.maximum(values, 0.0)
        result += np.float32(weight) * values
        total_weight += float(weight)
    if total_weight > 0:
        result /= np.float32(total_weight)
    return result


def top_k_sparse_graph(
    similarities: np.ndarray,
    *,
    k: int,
    min_similarity: float,
    mutual: bool,
    self_loop_weight: float,
) -> sparse.csr_matrix:
    if similarities.ndim != 2 or similarities.shape[0] != similarities.shape[1]:
        raise ValueError("Query graph similarity matrix must be square")
    node_count = similarities.shape[0]
    values = np.maximum(
        np.asarray(similarities, dtype=np.float32), 0.0
    ).copy()
    np.fill_diagonal(values, -np.inf)
    neighbor_count = min(k, max(0, node_count - 1))
    rows: list[int] = []
    columns: list[int] = []
    data: list[float] = []
    for row in range(node_count):
        if neighbor_count == 0:
            continue
        candidates = np.argpartition(
            -values[row], neighbor_count - 1
        )[:neighbor_count]
        candidates = candidates[
            np.argsort(-values[row, candidates], kind="stable")
        ]
        for column in candidates:
            similarity = float(values[row, column])
            if similarity >= min_similarity and np.isfinite(similarity):
                rows.append(row)
                columns.append(int(column))
                data.append(similarity)
    graph = sparse.csr_matrix(
        (data, (rows, columns)),
        shape=(node_count, node_count),
        dtype=np.float32,
    )
    if mutual:
        graph = graph.minimum(graph.T).tocsr()
    else:
        graph = graph.maximum(graph.T).tocsr()
    if self_loop_weight > 0:
        graph = graph + sparse.eye(
            node_count,
            dtype=np.float32,
            format="csr",
        ) * np.float32(self_loop_weight)
    graph.eliminate_zeros()
    return graph


def row_normalize_graph(graph: sparse.csr_matrix) -> sparse.csr_matrix:
    row_sums = np.asarray(graph.sum(axis=1)).reshape(-1)
    inverse = np.divide(
        1.0,
        row_sums,
        out=np.zeros_like(row_sums, dtype=np.float32),
        where=row_sums > 0,
    )
    return sparse.diags(inverse, dtype=np.float32) @ graph


def graph_neighbors(
    graph: sparse.csr_matrix,
    row: int,
) -> tuple[np.ndarray, np.ndarray]:
    start, end = graph.indptr[row], graph.indptr[row + 1]
    columns = graph.indices[start:end]
    values = graph.data[start:end]
    order = np.argsort(-values, kind="stable")
    return columns[order], values[order]

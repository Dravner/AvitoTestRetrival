import numpy as np
from scipy import sparse

from src.supervised.label_propagation import (
    LabelPropagationConfig,
    MultiLabelPropagation,
)


def test_label_propagation_reaches_unlabeled_neighbor() -> None:
    graph = sparse.csr_matrix(
        np.asarray(
            [[1.0, 1.0, 0.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0]],
            dtype=np.float32,
        )
    )
    labels = np.asarray([[1.0], [0.0], [0.0]], dtype=np.float32)
    result = MultiLabelPropagation(
        LabelPropagationConfig(
            name="test",
            alpha=0.9,
            max_iterations=100,
            tolerance=1e-6,
            clamp_mode="hard",
            clamp_strength=1.0,
        )
    ).fit_predict(graph, labels, np.asarray([True, False, False]))

    assert result.scores[1, 0] > 0
    assert result.scores[2, 0] > 0
    assert result.scores[0, 0] == 1.0


def test_sparse_graph_weights_are_nonnegative() -> None:
    from src.supervised.query_graph import top_k_sparse_graph

    graph = top_k_sparse_graph(
        np.asarray([[1.0, -0.2], [-0.2, 1.0]], dtype=np.float32),
        k=1,
        min_similarity=0.0,
        mutual=False,
        self_loop_weight=0.1,
    )

    assert graph.nnz == 2
    assert np.all(graph.data >= 0)

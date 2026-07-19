import numpy as np
from scipy import sparse

from src.supervised.label_propagation import (
    LabelPropagationConfig,
    MultiLabelPropagation,
)


def test_validation_labels_do_not_change_oof_propagation() -> None:
    graph = sparse.csr_matrix(np.ones((3, 3), dtype=np.float32))
    training_only = np.asarray(
        [[1.0, 0.0], [0.0, 0.0], [0.0, 0.0]],
        dtype=np.float32,
    )
    leaked = training_only.copy()
    leaked[1, 1] = 1.0
    labeled_mask = np.asarray([True, False, False])
    propagation = MultiLabelPropagation(
        LabelPropagationConfig(
            name="test",
            alpha=0.8,
            max_iterations=50,
            tolerance=1e-6,
            clamp_mode="hard",
            clamp_strength=1.0,
        )
    )

    clean_result = propagation.fit_predict(
        graph, training_only, labeled_mask
    )
    ignored_validation_result = propagation.fit_predict(
        graph,
        np.where(labeled_mask[:, None], leaked, 0.0),
        labeled_mask,
    )

    assert np.allclose(
        clean_result.scores, ignored_validation_result.scores
    )

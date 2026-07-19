import numpy as np

from src.supervised.query_prototypes import (
    ArticlePrototypeModel,
    PrototypeConfig,
)


def test_centroid_supports_multilabel_and_singleton_articles() -> None:
    matrix = np.asarray(
        [[1.0, 0.0], [0.8, 0.2], [0.0, 1.0]],
        dtype=np.float32,
    )
    model = ArticlePrototypeModel(
        ["a", "b"],
        PrototypeConfig(
            name="test",
            multiple=True,
            weighting="inverse_labels",
            aggregation="max",
        ),
    ).fit(
        matrix,
        [("a", "b"), ("a",), ("b",)],
        query_ids=[1, 2, 3],
    )

    batch = model.score(np.asarray([[1.0, 0.0]], dtype=np.float32))

    assert model.train_frequency.tolist() == [2, 2]
    assert batch.score.shape == (1, 2)
    assert batch.prototype_count.min() >= 1


def test_multiple_prototypes_use_maximum_similarity() -> None:
    matrix = np.asarray(
        [[1.0, 0.0], [0.95, 0.05], [0.0, 1.0], [0.05, 0.95]],
        dtype=np.float32,
    )
    model = ArticlePrototypeModel(
        ["a"],
        PrototypeConfig(
            name="multi",
            multiple=True,
            weighting="none",
            aggregation="max",
        ),
        prototype_thresholds=(2, 10, 20),
    ).fit(matrix, [("a",)] * 4, query_ids=[1, 2, 3, 4])

    batch = model.score(np.asarray([[0.0, 1.0]], dtype=np.float32))

    assert model.prototype_count[0] == 2
    assert batch.max_similarity[0, 0] > 0.99

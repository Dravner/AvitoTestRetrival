import numpy as np

from src.supervised.query_knn import KNNConfig, QueryKNN


def test_knn_multilabel_voting_and_weak_neighbor_fallback() -> None:
    model = QueryKNN(
        ["a", "b", "open"],
        KNNConfig(
            name="test",
            k=2,
            voting="similarity",
            min_similarity=0.3,
            space_weights={"qwen": 1.0},
        ),
    ).fit([("a", "b"), ("b",)], query_ids=[1, 2])
    batch = model.score(
        {"qwen": np.asarray([[0.9, 0.4], [0.2, 0.1]], dtype=np.float32)}
    )

    assert batch.score[0, 1] > batch.score[0, 0]
    assert batch.voter_count[0, 1] == 2
    assert np.all(batch.score[1] == 0)
    assert not batch.known_article[0, 2]


def test_knn_training_ids_are_explicit() -> None:
    model = QueryKNN(
        ["a"],
        KNNConfig(
            name="test",
            k=1,
            voting="uniform",
            min_similarity=0.0,
            space_weights={"char": 1.0},
        ),
    ).fit([("a",)], query_ids=[42])

    assert model.training_query_ids == (42,)

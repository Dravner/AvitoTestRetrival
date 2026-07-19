from __future__ import annotations

import pandas as pd

from src.features.dataset_builder import add_train_fold_frequency
from src.features.feature_registry import default_feature_registry
from src.retrieval.evaluation import QueryRecord


def test_article_frequency_excludes_validation_fold_labels() -> None:
    records = [
        QueryRecord(1, "q1", ("a",)),
        QueryRecord(2, "q2", ("a", "b")),
        QueryRecord(3, "q3", ("b",)),
    ]
    frame = pd.DataFrame(
        {
            "query_id": [1, 1, 2, 2, 3, 3],
            "article_id": ["a", "b", "a", "b", "a", "b"],
            "fold_id": [0, 0, 1, 1, 1, 1],
        }
    )

    result = add_train_fold_frequency(frame, records)
    frequencies = {
        (int(row.query_id), str(row.article_id)): int(
            row.article_frequency_train_fold
        )
        for row in result.itertuples(index=False)
    }

    assert frequencies[(1, "a")] == 1
    assert frequencies[(1, "b")] == 2
    assert frequencies[(2, "a")] == 1
    assert frequencies[(2, "b")] == 0
    assert frequencies[(3, "a")] == 1
    assert frequencies[(3, "b")] == 0


def test_test_prior_uses_full_calibration_labels() -> None:
    calibration = [
        QueryRecord(1, "q1", ("a",)),
        QueryRecord(2, "q2", ("a", "b")),
    ]
    test_pairs = pd.DataFrame(
        {
            "query_id": [100, 100],
            "article_id": ["a", "b"],
            "fold_id": [-1, -1],
        }
    )

    result = add_train_fold_frequency(test_pairs, calibration)

    assert result["article_frequency_train_fold"].tolist() == [2, 1]


def test_all_supervised_registry_features_require_oof() -> None:
    registry = default_feature_registry()
    supervised_sources = {
        "centroids",
        "query_knn",
        "label_propagation",
        "train_fold_prior",
    }
    supervised = [
        definition
        for definition in registry.definitions
        if definition.source in supervised_sources
    ]

    assert supervised
    assert all(definition.requires_oof for definition in supervised)
    assert registry.by_name()["previous_final_score"].requires_oof

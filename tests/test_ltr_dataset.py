from __future__ import annotations

import pandas as pd
import pytest

from src.features.dataset_builder import assert_group_integrity
from src.features.feature_registry import default_feature_registry
from src.ltr.catboost_ranker import candidate_subset


def test_one_group_id_corresponds_to_one_query() -> None:
    frame = pd.DataFrame(
        {
            "query_id": [1, 1, 2],
            "group_id": [1, 1, 2],
        }
    )
    assert_group_integrity(frame)


def test_group_integrity_rejects_shared_group() -> None:
    frame = pd.DataFrame(
        {
            "query_id": [1, 2],
            "group_id": [7, 7],
        }
    )
    with pytest.raises(AssertionError):
        assert_group_integrity(frame)


def test_candidate_limit_keeps_positive_outside_cutoff() -> None:
    frame = pd.DataFrame(
        {
            "candidate_rank": [1, 2, 101],
            "label": [0, 0, 1],
        }
    )
    selected = candidate_subset(frame, candidate_count=2)
    assert selected.index.tolist() == [0, 1, 2]


def test_feature_registry_has_no_duplicate_names() -> None:
    registry = default_feature_registry()
    assert len(registry.feature_names) == len(set(registry.feature_names))


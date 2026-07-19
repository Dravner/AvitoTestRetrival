from __future__ import annotations

import pytest

from src.ltr.metrics import average_precision_at_k, map_at_k


def test_average_precision_at_10_manual_example() -> None:
    value = average_precision_at_k([1, 0, 1, 0], k=10)
    assert value == pytest.approx((1.0 + 2.0 / 3.0) / 2.0)


def test_map_at_10_manual_two_query_example() -> None:
    value = map_at_k(
        query_ids=[1, 1, 1, 2, 2],
        labels=[1, 0, 1, 0, 1],
        scores=[0.9, 0.8, 0.7, 0.9, 0.8],
        k=10,
    )
    expected_q1 = (1.0 + 2.0 / 3.0) / 2.0
    expected_q2 = 1.0 / 2.0
    assert value == pytest.approx((expected_q1 + expected_q2) / 2.0)


def test_map_at_10_is_zero_without_relevant_articles() -> None:
    assert map_at_k([1, 1], [0, 0], [0.9, 0.8], k=10) == 0.0


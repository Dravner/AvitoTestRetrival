from __future__ import annotations

import numpy as np
import pytest

from src.ensemble.score_normalization import normalize_scores


def test_min_max_normalization() -> None:
    values = normalize_scores(
        np.asarray([2.0, 4.0, 6.0]), "min_max"
    )
    assert values.tolist() == pytest.approx([0.0, 0.5, 1.0])


def test_z_score_normalization_has_zero_mean() -> None:
    values = normalize_scores(
        np.asarray([1.0, 2.0, 3.0]), "z_score"
    )
    assert float(values.mean()) == pytest.approx(0.0, abs=1e-7)
    assert float(values.std()) == pytest.approx(1.0, abs=1e-7)


def test_rank_percentile_preserves_order() -> None:
    values = normalize_scores(
        np.asarray([0.2, 0.9, 0.4]), "rank_percentile"
    )
    assert values[1] > values[2] > values[0]
    assert values.min() == pytest.approx(0.0)
    assert values.max() == pytest.approx(1.0)


def test_softmax_is_normalized() -> None:
    values = normalize_scores(
        np.asarray([1.0, 2.0, 3.0]),
        "softmax",
        temperature=0.5,
    )
    assert float(values.sum()) == pytest.approx(1.0)
    assert values[2] > values[1] > values[0]


def test_constant_scores_are_safe() -> None:
    assert normalize_scores(
        np.asarray([5.0, 5.0]), "min_max"
    ).tolist() == [0.0, 0.0]
    assert normalize_scores(
        np.asarray([5.0, 5.0]), "z_score"
    ).tolist() == [0.0, 0.0]


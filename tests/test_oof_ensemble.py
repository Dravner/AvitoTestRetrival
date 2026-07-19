from __future__ import annotations

import pandas as pd
import pytest

from src.ensemble.rank_ensemble import (
    ensemble_model_scores,
    validate_oof_coverage,
)


def test_oof_ensemble_combines_only_validation_fold_models() -> None:
    scores = pd.DataFrame(
        {
            "query_id": [1, 1, 1, 1, 2, 2, 2, 2],
            "article_id": ["a", "b", "a", "b"] * 2,
            "label": [1, 0, 1, 0, 0, 1, 0, 1],
            "fold_id": [0, 0, 0, 0, 1, 1, 1, 1],
            "seed": [42, 42, 52, 52, 42, 42, 52, 52],
            "model_id": [
                "seed_42_fold_0",
                "seed_42_fold_0",
                "seed_52_fold_0",
                "seed_52_fold_0",
                "seed_42_fold_1",
                "seed_42_fold_1",
                "seed_52_fold_1",
                "seed_52_fold_1",
            ],
            "raw_score": [2.0, 0.0, 3.0, 1.0, 0.0, 2.0, 1.0, 3.0],
        }
    )

    assert validate_oof_coverage(scores, seeds=[42, 52])
    predictions = ensemble_model_scores(
        scores, method="mean_raw"
    )

    assert len(predictions) == 4
    query_one = predictions[predictions["query_id"] == 1]
    assert query_one.sort_values("rank").iloc[0]["article_id"] == "a"


def test_oof_validator_rejects_wrong_fold_model() -> None:
    scores = pd.DataFrame(
        {
            "query_id": [1],
            "article_id": ["a"],
            "fold_id": [0],
            "seed": [42],
            "model_id": ["seed_42_fold_1"],
            "raw_score": [1.0],
        }
    )
    with pytest.raises(AssertionError):
        validate_oof_coverage(scores, seeds=[42])

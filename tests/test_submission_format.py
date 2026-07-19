from __future__ import annotations

import pandas as pd
import pytest

from src.ensemble.submission_builder import (
    build_submission_frame,
    validate_submission_frame,
)


def test_submission_has_exact_ranked_top_k() -> None:
    predictions = pd.DataFrame(
        {
            "query_id": [1, 1, 1, 2, 2, 2],
            "article_id": ["a", "b", "c", "a", "b", "c"],
            "score": [3.0, 2.0, 1.0, 1.0, 3.0, 2.0],
        }
    )
    submission = build_submission_frame(
        predictions, [1, 2], top_k=3
    )

    assert submission["answer"].tolist() == ["a b c", "b c a"]
    result = validate_submission_frame(
        submission,
        expected_query_ids=[1, 2],
        valid_article_ids=["a", "b", "c"],
        top_k=3,
        require_exact_top_k=True,
    )
    assert result["valid"] is True


def test_submission_rejects_duplicate_article_id() -> None:
    submission = pd.DataFrame(
        {"query_id": [1], "answer": ["a a b"]}
    )
    with pytest.raises(ValueError):
        validate_submission_frame(
            submission,
            expected_query_ids=[1],
            valid_article_ids=["a", "b"],
            top_k=3,
            require_exact_top_k=True,
        )


def test_submission_rejects_unknown_query() -> None:
    submission = pd.DataFrame(
        {"query_id": [2], "answer": ["a b"]}
    )
    with pytest.raises(ValueError):
        validate_submission_frame(
            submission,
            expected_query_ids=[1],
            valid_article_ids=["a", "b"],
            top_k=2,
            require_exact_top_k=True,
        )


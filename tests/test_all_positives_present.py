from __future__ import annotations

from src.features.dataset_builder import (
    assert_all_positives,
    candidate_frame,
)
from src.retrieval.evaluation import QueryRecord
from src.retrieval.candidate_pool import Candidate, CandidatePoolRecord


def test_ltr_candidate_frame_injects_every_positive() -> None:
    records = [
        QueryRecord(
            query_id=11,
            query_text="возврат денег",
            ground_truth=("article_a", "article_b"),
        )
    ]
    pools = [
        CandidatePoolRecord(
            query_id=11,
            query_text="возврат денег",
            ground_truth=("article_a", "article_b"),
            candidates=(
                Candidate(
                    article_id="article_a",
                    baseline_score=1.0,
                    sources={"bm25"},
                    ranks={"bm25": 1},
                ),
            ),
        )
    ]

    frame = candidate_frame(records, pools)

    assert set(frame.loc[frame["label"] == 1, "article_id"]) == {
        "article_a",
        "article_b",
    }
    assert_all_positives(frame, records)

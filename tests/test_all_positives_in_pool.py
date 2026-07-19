from __future__ import annotations

from src.retrieval.evaluation import QueryRecord
from src.retrieval.candidate_pool import build_candidate_pools


def test_all_ground_truth_articles_are_injected_for_training() -> None:
    pools = build_candidate_pools(
        [QueryRecord(1, "query", ("positive_a", "positive_b"))],
        candidate_files={},
        supervised_files={},
        pool_size=1,
        ensure_positives=True,
    )
    candidates = {value.article_id: value for value in pools[0].candidates}
    assert set(candidates) == {"positive_a", "positive_b"}
    assert all(value.positive_injected for value in candidates.values())

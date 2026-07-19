from __future__ import annotations

import json

from src.retrieval.evaluation import QueryRecord
from src.retrieval.candidate_pool import build_candidate_pools


def test_candidate_pool_deduplicates_and_tracks_sources(tmp_path) -> None:
    left = tmp_path / "left.jsonl"
    right = tmp_path / "right.jsonl"
    left.write_text(
        json.dumps(
            {
                "query_id": 1,
                "candidates": [
                    {
                        "article_id": "a",
                        "rank": 1,
                        "score": 2.0,
                        "best_chunk_ids": ["a_0"],
                    }
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    right.write_text(
        json.dumps(
            {
                "query_id": 1,
                "candidates": [
                    {
                        "article_id": "a",
                        "rank": 2,
                        "score": 0.8,
                        "best_chunk_ids": ["a_1"],
                    },
                    {
                        "article_id": "b",
                        "rank": 1,
                        "score": 0.9,
                    },
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    pools = build_candidate_pools(
        [QueryRecord(1, "query", ("a",))],
        candidate_files={
            "bm25": (left, 10),
            "char": (right, 10),
        },
        supervised_files={},
        pool_size=10,
        ensure_positives=False,
    )
    assert len(pools[0].candidates) == 2
    article_a = next(
        value for value in pools[0].candidates if value.article_id == "a"
    )
    assert article_a.sources == {"bm25", "char"}
    assert article_a.best_chunk_ids["bm25"] == ["a_0"]

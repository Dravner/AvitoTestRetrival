from __future__ import annotations

import pandas as pd

from src.ensemble.final_blend import blend_rankings


def test_final_blend_uses_rank_percentiles_and_union() -> None:
    random = pd.DataFrame(
        {
            "query_id": [1, 1],
            "article_id": ["a", "b"],
            "label": [1, 0],
            "score": [10.0, 2.0],
        }
    )
    grouped = pd.DataFrame(
        {
            "query_id": [1, 1],
            "article_id": ["b", "c"],
            "label": [0, 1],
            "score": [5.0, 1.0],
        }
    )

    result = blend_rankings(random, grouped, grouped_weight=0.25)

    assert set(result["article_id"]) == {"a", "b", "c"}
    assert result.sort_values("score", ascending=False).iloc[0][
        "article_id"
    ] == "a"
    assert set(result.loc[result["label"] == 1, "article_id"]) == {
        "a",
        "c",
    }

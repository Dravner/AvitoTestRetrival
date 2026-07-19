from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import pandas as pd


def build_submission_frame(
    predictions: pd.DataFrame,
    query_ids: Sequence[int],
    *,
    top_k: int = 10,
) -> pd.DataFrame:
    ranked = predictions.sort_values(
        ["query_id", "score", "article_id"],
        ascending=[True, False, True],
        kind="stable",
    ).drop_duplicates(["query_id", "article_id"])
    top = ranked.groupby("query_id", sort=True).head(top_k)
    answers = (
        top.groupby("query_id", sort=True)["article_id"]
        .apply(lambda values: " ".join(values.astype(str)))
        .rename("answer")
    )
    return pd.DataFrame({"query_id": list(map(int, query_ids))}).merge(
        answers,
        on="query_id",
        how="left",
        validate="one_to_one",
    )


def validate_submission_frame(
    submission: pd.DataFrame,
    *,
    expected_query_ids: Iterable[int],
    valid_article_ids: Iterable[str],
    top_k: int = 10,
    require_exact_top_k: bool = True,
) -> dict[str, int | bool]:
    if list(submission.columns) != ["query_id", "answer"]:
        raise ValueError(
            "Submission columns must be exactly query_id, answer"
        )
    expected = list(map(int, expected_query_ids))
    expected_set = set(expected)
    if len(submission) != len(expected):
        raise ValueError("Unexpected submission row count")
    if submission["query_id"].duplicated().any():
        raise ValueError("Duplicate query_id in submission")
    actual_set = set(map(int, submission["query_id"]))
    if actual_set != expected_set:
        raise ValueError("Submission query IDs do not match test IDs")
    if submission["answer"].isna().any():
        raise ValueError("Submission contains empty answers")
    valid_articles = set(map(str, valid_article_ids))
    minimum = top_k if require_exact_top_k else 1
    for row in submission.itertuples(index=False):
        values = str(row.answer).split()
        if not values:
            raise ValueError(f"Empty answer for query {row.query_id}")
        if len(values) < minimum or len(values) > top_k:
            raise ValueError(
                f"Invalid answer length for query {row.query_id}"
            )
        if len(values) != len(set(values)):
            raise ValueError(
                f"Duplicate article IDs for query {row.query_id}"
            )
        unknown = set(values) - valid_articles
        if unknown:
            raise ValueError(
                f"Unknown article IDs for query {row.query_id}: {unknown}"
            )
    return {
        "valid": True,
        "row_count": len(submission),
        "query_count": submission["query_id"].nunique(),
        "top_k": top_k,
    }


def write_submission(
    submission: pd.DataFrame,
    path: str | Path,
) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(target, index=False)


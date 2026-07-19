from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
import pandas as pd


def average_precision_at_k(
    labels: Sequence[int | bool], k: int = 10
) -> float:
    relevant_count = int(np.sum(labels))
    if relevant_count == 0:
        return 0.0
    hits = 0
    precision_sum = 0.0
    for rank, label in enumerate(labels[:k], start=1):
        if bool(label):
            hits += 1
            precision_sum += hits / rank
    return precision_sum / min(relevant_count, k)


def map_at_k(
    query_ids: Iterable[int],
    labels: Iterable[int | bool],
    scores: Iterable[float],
    *,
    k: int = 10,
) -> float:
    query_values = list(query_ids)
    label_values = list(labels)
    score_values = list(scores)
    frame = pd.DataFrame(
        {
            "query_id": query_values,
            "label": label_values,
            "score": score_values,
            "_position": np.arange(len(score_values)),
        }
    )
    values: list[float] = []
    for _, group in frame.groupby("query_id", sort=False):
        ranked = group.sort_values(
            ["score", "_position"],
            ascending=[False, True],
            kind="stable",
        )
        values.append(
            average_precision_at_k(ranked["label"].tolist(), k)
        )
    return float(np.mean(values)) if values else 0.0


def ranking_metrics(
    frame: pd.DataFrame,
    score_column: str,
    *,
    k: int = 10,
) -> dict[str, float]:
    ap_values: list[float] = []
    rr_values: list[float] = []
    recall_values: list[float] = []
    hit_values: list[float] = []
    for _, group in frame.groupby("query_id", sort=False):
        ranked = group.sort_values(
            [score_column, "article_id"],
            ascending=[False, True],
            kind="stable",
        )
        labels = ranked["label"].astype(int).tolist()
        relevant = sum(labels)
        ap_values.append(average_precision_at_k(labels, k))
        first = next(
            (rank for rank, label in enumerate(labels[:k], start=1) if label),
            None,
        )
        rr_values.append(0.0 if first is None else 1.0 / first)
        hits = sum(labels[:k])
        recall_values.append(hits / relevant if relevant else 0.0)
        hit_values.append(float(hits > 0))
    return {
        f"map_at_{k}": float(np.mean(ap_values)) if ap_values else 0.0,
        f"mrr_at_{k}": float(np.mean(rr_values)) if rr_values else 0.0,
        f"recall_at_{k}": (
            float(np.mean(recall_values)) if recall_values else 0.0
        ),
        f"hit_rate_at_{k}": (
            float(np.mean(hit_values)) if hit_values else 0.0
        ),
    }

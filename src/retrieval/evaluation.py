from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import pyarrow as pa
import pyarrow.ipc as ipc
import pyarrow.parquet as pq

from src.retrieval.article_score_aggregation import SearchResult


@dataclass(frozen=True, slots=True)
class QueryRecord:
    query_id: int
    query_text: str
    ground_truth: tuple[str, ...] = ()


def load_queries(path: str | Path) -> list[QueryRecord]:
    source_path = Path(path)
    with pa.memory_map(str(source_path), "r") as source:
        table = ipc.open_file(source).read_all()
    data = table.to_pydict()
    records: list[QueryRecord] = []
    for index, (query_id, query_text) in enumerate(
        zip(data["query_id"], data["query_text"], strict=True)
    ):
        ground_truth = ()
        if "ground_truth" in data:
            ground_truth = tuple(str(data["ground_truth"][index]).split())
        records.append(
            QueryRecord(
                query_id=int(query_id),
                query_text=str(query_text),
                ground_truth=ground_truth,
            )
        )
    return records


def calculate_metrics(
    records: Iterable[QueryRecord],
    predictions: dict[int, list[str]],
) -> dict[str, float | dict[str, float]]:
    rows = list(records)
    metric_values = {
        "map_at_10": [],
        "mrr_at_10": [],
        "recall_at_10": [],
        "recall_at_50": [],
        "recall_at_100": [],
        "hit_rate_at_10": [],
    }
    grouped_ap: dict[str, list[float]] = {
        "1": [],
        "2": [],
        "3+": [],
    }

    for record in rows:
        relevant = set(record.ground_truth)
        ranked = predictions.get(record.query_id, [])
        ap10 = average_precision_at_k(ranked, relevant, 10)
        metric_values["map_at_10"].append(ap10)
        metric_values["mrr_at_10"].append(reciprocal_rank_at_k(ranked, relevant, 10))
        metric_values["recall_at_10"].append(recall_at_k(ranked, relevant, 10))
        metric_values["recall_at_50"].append(recall_at_k(ranked, relevant, 50))
        metric_values["recall_at_100"].append(recall_at_k(ranked, relevant, 100))
        metric_values["hit_rate_at_10"].append(
            float(any(article_id in relevant for article_id in ranked[:10]))
        )
        group = "1" if len(relevant) == 1 else "2" if len(relevant) == 2 else "3+"
        grouped_ap[group].append(ap10)

    result: dict[str, float | dict[str, float]] = {
        name: sum(values) / len(values) if values else 0.0
        for name, values in metric_values.items()
    }
    result["map_at_10_by_relevant_count"] = {
        group: sum(values) / len(values) if values else 0.0
        for group, values in grouped_ap.items()
    }
    return result


def average_precision_at_k(
    ranked: list[str],
    relevant: set[str],
    k: int,
) -> float:
    if not relevant:
        return 0.0
    hits = 0
    precision_sum = 0.0
    for rank, article_id in enumerate(ranked[:k], start=1):
        if article_id in relevant:
            hits += 1
            precision_sum += hits / rank
    return precision_sum / min(len(relevant), k)


def reciprocal_rank_at_k(
    ranked: list[str],
    relevant: set[str],
    k: int,
) -> float:
    for rank, article_id in enumerate(ranked[:k], start=1):
        if article_id in relevant:
            return 1.0 / rank
    return 0.0


def recall_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    return len(relevant & set(ranked[:k])) / len(relevant)


def write_candidates(
    path: str | Path,
    records: list[QueryRecord],
    results: dict[int, list[SearchResult]],
) -> None:
    target = Path(path)
    temporary = target.with_suffix(target.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for record in records:
            value = {
                "query_id": record.query_id,
                "query_text": record.query_text,
                "ground_truth": list(record.ground_truth),
                "candidates": [
                    result.to_dict()
                    for result in results.get(record.query_id, [])
                ],
            }
            stream.write(json.dumps(value, ensure_ascii=False))
            stream.write("\n")
    temporary.replace(target)


def write_features_parquet(
    path: str | Path,
    records: list[QueryRecord],
    results: dict[int, list[SearchResult]],
) -> None:
    rows: list[dict[str, Any]] = []
    record_by_id = {record.query_id: record for record in records}
    for query_id in sorted(results):
        record = record_by_id[query_id]
        relevant = set(record.ground_truth)
        for result in results[query_id]:
            row: dict[str, Any] = {
                "query_id": query_id,
                "query_text": record.query_text,
                "article_id": result.article_id,
                "score": result.score,
                "rank": result.rank,
                "best_chunk_ids": result.best_chunk_ids,
                "is_relevant": result.article_id in relevant,
            }
            row.update(result.feature_values)
            rows.append(row)
    table = pa.Table.from_pylist(rows)
    target = Path(path)
    temporary = target.with_suffix(target.suffix + ".tmp")
    pq.write_table(table, temporary, compression="zstd")
    temporary.replace(target)


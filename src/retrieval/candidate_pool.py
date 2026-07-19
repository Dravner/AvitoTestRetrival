from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pyarrow.parquet as pq

from src.retrieval.evaluation import QueryRecord


@dataclass(slots=True)
class Candidate:
    article_id: str
    baseline_score: float = 0.0
    sources: set[str] = field(default_factory=set)
    ranks: dict[str, int] = field(default_factory=dict)
    scores: dict[str, float] = field(default_factory=dict)
    best_chunk_ids: dict[str, list[str]] = field(default_factory=dict)
    positive_injected: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "article_id": self.article_id,
            "baseline_score": self.baseline_score,
            "sources": sorted(self.sources),
            "ranks": self.ranks,
            "scores": self.scores,
            "best_chunk_ids": self.best_chunk_ids,
            "positive_injected": self.positive_injected,
        }


@dataclass(frozen=True, slots=True)
class CandidatePoolRecord:
    query_id: int | str
    query_text: str
    ground_truth: tuple[str, ...]
    candidates: tuple[Candidate, ...]


def build_candidate_pools(
    records: Sequence[QueryRecord],
    *,
    candidate_files: Mapping[str, tuple[str | Path, int]],
    supervised_files: Mapping[str, tuple[str | Path, str, int]],
    pool_size: int,
    ensure_positives: bool,
) -> list[CandidatePoolRecord]:
    pools: dict[int | str, dict[str, Candidate]] = {
        record.query_id: {} for record in records
    }
    record_by_id = {record.query_id: record for record in records}
    for source, (path, top_k) in candidate_files.items():
        candidate_path = Path(path)
        if not candidate_path.exists():
            continue
        with candidate_path.open("r", encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                query_id = row["query_id"]
                if query_id not in pools:
                    continue
                for value in row.get("candidates", [])[:top_k]:
                    add_candidate(
                        pools[query_id],
                        source=source,
                        article_id=str(value["article_id"]),
                        rank=int(value.get("rank", 0) or 0),
                        score=float(value.get("score", 0.0)),
                        best_chunk_ids=[
                            str(item)
                            for item in value.get("best_chunk_ids", [])
                        ],
                    )
    for source, (path, score_column, top_k) in supervised_files.items():
        feature_path = Path(path)
        if not feature_path.exists():
            continue
        table = pq.read_table(
            feature_path,
            columns=["query_id", "article_id", score_column],
        )
        frame = table.to_pandas()
        for query_id, group in frame.groupby("query_id", sort=False):
            if query_id not in pools:
                continue
            values = group.sort_values(
                [score_column, "article_id"],
                ascending=[False, True],
                kind="stable",
            ).head(top_k)
            for rank, row in enumerate(values.itertuples(index=False), start=1):
                add_candidate(
                    pools[query_id],
                    source=source,
                    article_id=str(row.article_id),
                    rank=rank,
                    score=float(getattr(row, score_column)),
                    best_chunk_ids=[],
                )
    result: list[CandidatePoolRecord] = []
    for query_id, values in pools.items():
        record = record_by_id[query_id]
        for candidate in values.values():
            candidate.baseline_score = reciprocal_rank_fusion(candidate.ranks)
        ranked = sorted(
            values.values(),
            key=lambda candidate: (
                -candidate.baseline_score,
                candidate.article_id,
            ),
        )
        selected = ranked[:pool_size]
        selected_ids = {candidate.article_id for candidate in selected}
        if ensure_positives:
            for article_id in record.ground_truth:
                if article_id in selected_ids:
                    continue
                candidate = values.get(article_id) or Candidate(article_id)
                candidate.positive_injected = True
                candidate.sources.add("ground_truth")
                selected.append(candidate)
                selected_ids.add(article_id)
        result.append(
            CandidatePoolRecord(
                query_id=query_id,
                query_text=record.query_text,
                ground_truth=tuple(record.ground_truth),
                candidates=tuple(selected),
            )
        )
    return result


def add_candidate(
    values: dict[str, Candidate],
    *,
    source: str,
    article_id: str,
    rank: int,
    score: float,
    best_chunk_ids: Sequence[str],
) -> None:
    candidate = values.setdefault(article_id, Candidate(article_id))
    candidate.sources.add(source)
    candidate.ranks[source] = rank
    candidate.scores[source] = score
    if best_chunk_ids:
        candidate.best_chunk_ids[source] = list(best_chunk_ids)


def reciprocal_rank_fusion(
    ranks: Mapping[str, int],
    constant: float = 60.0,
) -> float:
    return float(
        sum(
            1.0 / (constant + rank)
            for rank in ranks.values()
            if rank > 0
        )
    )


def candidate_recall(
    pools: Iterable[CandidatePoolRecord],
    k: int,
) -> float:
    recalls: list[float] = []
    for pool in pools:
        relevant = set(pool.ground_truth)
        if not relevant:
            continue
        retrieved = {
            candidate.article_id for candidate in pool.candidates[:k]
        }
        recalls.append(len(retrieved & relevant) / len(relevant))
    return float(np.mean(recalls)) if recalls else 0.0


def write_candidate_pools(
    path: str | Path,
    pools: Iterable[CandidatePoolRecord],
) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for pool in pools:
            stream.write(
                json.dumps(
                    {
                        "query_id": pool.query_id,
                        "query_text": pool.query_text,
                        "ground_truth": list(pool.ground_truth),
                        "candidates": [
                            candidate.to_dict()
                            for candidate in pool.candidates
                        ],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    temporary.replace(target)


def load_candidate_pools(
    path: str | Path,
) -> list[CandidatePoolRecord]:
    values: list[CandidatePoolRecord] = []
    with Path(path).open("r", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            candidates = []
            for raw in row["candidates"]:
                candidates.append(
                    Candidate(
                        article_id=str(raw["article_id"]),
                        baseline_score=float(raw["baseline_score"]),
                        sources=set(raw["sources"]),
                        ranks={
                            str(key): int(value)
                            for key, value in raw["ranks"].items()
                        },
                        scores={
                            str(key): float(value)
                            for key, value in raw["scores"].items()
                        },
                        best_chunk_ids={
                            str(key): [str(item) for item in value]
                            for key, value in raw[
                                "best_chunk_ids"
                            ].items()
                        },
                        positive_injected=bool(
                            raw.get("positive_injected", False)
                        ),
                    )
                )
            values.append(
                CandidatePoolRecord(
                    query_id=row["query_id"],
                    query_text=str(row["query_text"]),
                    ground_truth=tuple(
                        str(value) for value in row.get("ground_truth", [])
                    ),
                    candidates=tuple(candidates),
                )
            )
    return values

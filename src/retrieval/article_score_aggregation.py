from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class AggregationConfig:
    chunk_score_threshold: float = 1.0
    best_chunk_count: int = 3
    weights: dict[str, float] = field(
        default_factory=lambda: {
            "bm25_title_score": 0.7,
            "bm25_fulltext_score": 0.35,
            "bm25_chunk_max": 1.0,
        }
    )

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "AggregationConfig":
        return cls(
            chunk_score_threshold=float(values.get("chunk_score_threshold", 1.0)),
            best_chunk_count=int(values.get("best_chunk_count", 3)),
            weights={
                str(name): float(weight)
                for name, weight in (values.get("weights") or {}).items()
            },
        )


@dataclass(slots=True)
class SearchResult:
    article_id: str
    score: float
    rank: int
    best_chunk_ids: list[str]
    feature_values: dict[str, float | int]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def linear_score(
    feature_values: dict[str, float | int],
    weights: dict[str, float],
) -> float:
    return sum(
        float(feature_values.get(feature_name, 0.0)) * float(weight)
        for feature_name, weight in weights.items()
    )


def rank_feature_values(
    article_features: dict[str, dict[str, float | int]],
    weights: dict[str, float],
    best_chunk_ids: dict[str, list[str]],
    top_k: int,
) -> list[SearchResult]:
    ranked = sorted(
        (
            (
                linear_score(features, weights),
                article_id,
                features,
            )
            for article_id, features in article_features.items()
        ),
        key=lambda item: (-item[0], _sortable_id(item[1])),
    )
    return [
        SearchResult(
            article_id=article_id,
            score=float(score),
            rank=rank,
            best_chunk_ids=list(best_chunk_ids.get(article_id, [])),
            feature_values=dict(features),
        )
        for rank, (score, article_id, features) in enumerate(
            ranked[:top_k],
            start=1,
        )
    ]


def _sortable_id(value: str) -> tuple[int, int | str]:
    return (0, int(value)) if value.isdigit() else (1, value)


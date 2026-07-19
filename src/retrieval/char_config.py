from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from src.retrieval.char_tfidf import (
    CharAggregationConfig,
    CharNormalizationConfig,
    CharTfidfConfig,
)


@dataclass(frozen=True, slots=True)
class CharExperimentConfig:
    name: str
    weights: dict[str, float]


@dataclass(frozen=True, slots=True)
class FusionConfig:
    score_weights: tuple[float, ...]
    rank_weights: tuple[float, ...]
    rank_constants: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class CharRetrievalConfig:
    normalization: CharNormalizationConfig
    aggregation: CharAggregationConfig
    index_variants: tuple[CharTfidfConfig, ...]
    candidate_top_k: int
    batch_size: int
    aggregation_experiments: tuple[CharExperimentConfig, ...]
    fusion: FusionConfig

    @classmethod
    def from_yaml(cls, path: str | Path) -> "CharRetrievalConfig":
        with Path(path).open("r", encoding="utf-8") as stream:
            raw: dict[str, Any] = yaml.safe_load(stream) or {}
        aggregation_raw = raw.get("aggregation") or {}
        evaluation = raw.get("evaluation") or {}
        fusion = evaluation.get("fusion") or {}
        return cls(
            normalization=CharNormalizationConfig(
                **(raw.get("normalization") or {})
            ),
            aggregation=CharAggregationConfig(
                chunk_score_threshold=float(
                    aggregation_raw.get("chunk_score_threshold", 0.15)
                ),
                best_chunk_count=int(
                    aggregation_raw.get("best_chunk_count", 3)
                ),
                weights={
                    str(name): float(weight)
                    for name, weight in (
                        aggregation_raw.get("weights") or {}
                    ).items()
                },
            ),
            index_variants=tuple(
                CharTfidfConfig.from_dict(value)
                for value in raw.get("index_variants", [])
            ),
            candidate_top_k=int(evaluation.get("candidate_top_k", 100)),
            batch_size=int(evaluation.get("batch_size", 64)),
            aggregation_experiments=tuple(
                CharExperimentConfig(
                    name=str(value["name"]),
                    weights={
                        str(name): float(weight)
                        for name, weight in (value.get("weights") or {}).items()
                    },
                )
                for value in evaluation.get(
                    "aggregation_experiments",
                    [],
                )
            ),
            fusion=FusionConfig(
                score_weights=tuple(
                    float(value)
                    for value in fusion.get("score_weights", [0.5])
                ),
                rank_weights=tuple(
                    float(value)
                    for value in fusion.get("rank_weights", [0.5])
                ),
                rank_constants=tuple(
                    int(value)
                    for value in fusion.get("rank_constants", [60])
                ),
            ),
        )


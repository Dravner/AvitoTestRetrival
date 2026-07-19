from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from src.retrieval.article_score_aggregation import AggregationConfig
from src.retrieval.bm25_plus import BM25Config
from src.retrieval.lexical_tokenizer import TokenizerConfig


@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    name: str
    weights: dict[str, float]


@dataclass(frozen=True, slots=True)
class RetrievalConfig:
    tokenizers: dict[str, TokenizerConfig]
    bm25: BM25Config
    aggregation: AggregationConfig
    candidate_top_k: int
    selection_tokenizer: str
    bm25_plus_deltas: tuple[float, ...]
    experiments: tuple[ExperimentConfig, ...]

    @classmethod
    def from_yaml(cls, path: str | Path) -> "RetrievalConfig":
        with Path(path).open("r", encoding="utf-8") as stream:
            raw: dict[str, Any] = yaml.safe_load(stream) or {}
        evaluation = raw.get("evaluation") or {}
        return cls(
            tokenizers={
                str(name): TokenizerConfig.from_dict(values or {})
                for name, values in (raw.get("tokenizers") or {}).items()
            },
            bm25=BM25Config.from_dict(raw.get("bm25") or {}),
            aggregation=AggregationConfig.from_dict(raw.get("aggregation") or {}),
            candidate_top_k=int(evaluation.get("candidate_top_k", 100)),
            selection_tokenizer=str(evaluation.get("selection_tokenizer", "raw")),
            bm25_plus_deltas=tuple(
                float(value)
                for value in evaluation.get(
                    "bm25_plus_deltas",
                    [float((raw.get("bm25") or {}).get("delta", 1.0))],
                )
            ),
            experiments=tuple(
                ExperimentConfig(
                    name=str(value["name"]),
                    weights={
                        str(name): float(weight)
                        for name, weight in (value.get("weights") or {}).items()
                    },
                )
                for value in evaluation.get("experiments", [])
            ),
        )

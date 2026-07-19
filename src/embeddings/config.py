from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from src.embeddings.local_qwen_embedder import EmbedderConfig


@dataclass(frozen=True, slots=True)
class InstructionVariant:
    name: str
    use_query_instruction: bool
    query_instruction: str


@dataclass(frozen=True, slots=True)
class DenseAggregationExperiment:
    name: str
    weights: dict[str, float]


@dataclass(frozen=True, slots=True)
class QwenPipelineConfig:
    embedder: EmbedderConfig
    instructions: tuple[InstructionVariant, ...]
    chunk_score_threshold: float
    weighted_top3_weights: tuple[float, float, float]
    best_chunk_count: int
    default_weights: dict[str, float]
    aggregation_experiments: tuple[DenseAggregationExperiment, ...]
    folds: int
    candidate_top_k: int
    score_fusion_methods: tuple[str, ...]
    two_channel_dense_weights: tuple[float, ...]
    three_channel_step: float
    reciprocal_rank_constant: int
    paths: dict[str, str]

    @classmethod
    def from_yaml(cls, path: str | Path) -> "QwenPipelineConfig":
        with Path(path).open("r", encoding="utf-8") as stream:
            raw: dict[str, Any] = yaml.safe_load(stream) or {}
        model = raw["model"]
        inference = raw["inference"]
        aggregation = raw["aggregation"]
        evaluation = raw["evaluation"]
        return cls(
            embedder=EmbedderConfig(
                model_name=str(model["model_name"]),
                parameter_limit=int(model["parameter_limit"]),
                license=str(model["license"]),
                source=str(model["source"]),
                cache_dir=(
                    None if model.get("cache_dir") is None else str(model["cache_dir"])
                ),
                local_files_only=bool(model.get("local_files_only", False)),
                offline_after_download=bool(model.get("offline_after_download", True)),
                trust_remote_code=bool(model.get("trust_remote_code", False)),
                device=str(inference.get("device", "auto")),
                dtype=str(inference.get("dtype", "bfloat16")),
                batch_size=int(inference.get("batch_size", 2)),
                min_batch_size=int(inference.get("min_batch_size", 1)),
                max_length=int(inference.get("max_length", 512)),
                fulltext_max_length=int(inference.get("fulltext_max_length", 1024)),
                normalize_embeddings=bool(
                    inference.get("normalize_embeddings", True)
                ),
                embedding_dimension=int(inference.get("embedding_dimension", 1024)),
                progress_bar=bool(inference.get("progress_bar", True)),
                resume=bool(inference.get("resume", True)),
                output_dtype=str(inference.get("output_dtype", "float32")),
                revision=(
                    None
                    if model.get("revision") is None
                    else str(model["revision"])
                ),
            ),
            instructions=tuple(
                InstructionVariant(
                    name=str(name),
                    use_query_instruction=bool(
                        value.get("use_query_instruction", False)
                    ),
                    query_instruction=str(value.get("query_instruction", "")),
                )
                for name, value in raw["instructions"]["variants"].items()
            ),
            chunk_score_threshold=float(aggregation["chunk_score_threshold"]),
            weighted_top3_weights=tuple(
                float(value) for value in aggregation["weighted_top3_weights"]
            ),
            best_chunk_count=int(aggregation["best_chunk_count"]),
            default_weights={
                str(name): float(weight)
                for name, weight in aggregation["default_weights"].items()
            },
            aggregation_experiments=tuple(
                DenseAggregationExperiment(
                    name=str(value["name"]),
                    weights={
                        str(name): float(weight)
                        for name, weight in value["weights"].items()
                    },
                )
                for value in aggregation["experiments"]
            ),
            folds=int(evaluation["folds"]),
            candidate_top_k=int(evaluation["candidate_top_k"]),
            score_fusion_methods=tuple(evaluation["score_fusion_methods"]),
            two_channel_dense_weights=tuple(
                float(value) for value in evaluation["two_channel_dense_weights"]
            ),
            three_channel_step=float(evaluation["three_channel_step"]),
            reciprocal_rank_constant=int(evaluation["reciprocal_rank_constant"]),
            paths={str(name): str(value) for name, value in raw["paths"].items()},
        )

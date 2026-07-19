from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from src.embeddings.artifacts import (
    embedding_is_normalized,
    load_embedding,
    read_metadata_parquet,
    write_json,
)
from src.embeddings.config import QwenPipelineConfig
from src.retrieval.char_tfidf import CharTfidfRetriever
from src.retrieval.dense_retriever import DenseFeatureBatch, DenseRetriever
from src.retrieval.dense_score_aggregation import normalize_for_fusion, rank_rows
from src.retrieval.evaluation import (
    QueryRecord,
    load_queries,
    write_candidates,
    write_features_parquet,
)
from src.retrieval.oof_selection import (
    OOFSelection,
    ScoreConfiguration,
    metrics_for_scores,
    select_oof,
)
from src.retrieval.retrieval_fusion import load_bm25_score_batch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate local Qwen dense retrieval and local fusion."
    )
    parser.add_argument("--config", required=True, type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = QwenPipelineConfig.from_yaml(args.config)
    embeddings_dir = Path(config.paths["embeddings_dir"])
    output_dir = Path(config.paths["retrieval_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    calibration = load_queries(config.paths["calibration_path"])
    test = load_queries(config.paths["test_path"])

    retriever = load_dense_retriever(config, embeddings_dir)
    dense_batches: dict[str, DenseFeatureBatch] = {}
    dense_configurations: list[ScoreConfiguration] = []
    for instruction in config.instructions:
        query_embeddings = load_embedding(
            embeddings_dir
            / f"calibration_query_embeddings_{instruction.name}.npy"
        )
        _validate_query_embeddings(query_embeddings, calibration, config)
        batch = retriever.batch_features(query_embeddings)
        dense_batches[instruction.name] = batch
        for experiment in config.aggregation_experiments:
            dense_configurations.append(
                ScoreConfiguration(
                    name=f"dense::{instruction.name}::{experiment.name}",
                    scores=batch.scores(experiment.weights),
                    metadata={
                        "kind": "dense",
                        "instruction": instruction.name,
                        "aggregation": experiment.name,
                        "weights": experiment.weights,
                    },
                )
            )

    dense_selection = select_oof(
        calibration,
        retriever.article_ids,
        dense_configurations,
        config.folds,
        config.candidate_top_k,
    )
    dense_final = dense_selection.final_configuration
    dense_instruction = str(dense_final.metadata["instruction"])
    dense_batch = dense_batches[dense_instruction]

    bm25_scores, bm25_features, _ = load_bm25_score_batch(
        calibration,
        retriever.article_ids,
        config.paths["bm25_index_dir"],
        config.paths["bm25_best_config"],
    )
    char_scores, char_features, char_batch = load_char_scores(
        calibration,
        retriever.article_ids,
        config,
    )

    two_channel = build_two_channel_configurations(
        dense_selection.oof_scores,
        bm25_scores,
        config,
    )
    two_selection = select_oof(
        calibration,
        retriever.article_ids,
        two_channel,
        config.folds,
        config.candidate_top_k,
    )
    three_channel = build_three_channel_configurations(
        dense_selection.oof_scores,
        bm25_scores,
        char_scores,
        config,
    )
    three_selection = select_oof(
        calibration,
        retriever.article_ids,
        three_channel,
        config.folds,
        config.candidate_top_k,
    )

    family_selections = {
        "dense": dense_selection,
        "dense_bm25": two_selection,
        "dense_bm25_char": three_selection,
    }
    selected_family = max(
        family_selections,
        key=lambda name: (
            float(family_selections[name].oof_metrics["map_at_10"]),
            float(family_selections[name].oof_metrics["recall_at_100"]),
            name,
        ),
    )
    family_selection = family_selections[selected_family]

    final_calibration_scores = apply_final_family(
        selected_family,
        dense_final.scores,
        bm25_scores,
        char_scores,
        family_selection.final_configuration.metadata,
        config,
    )
    calibration_features = {
        **dense_batch.feature_arrays,
        **bm25_features,
        **char_features,
        "qwen_dense_combined_score": dense_final.scores,
        "qwen_dense_oof_score": dense_selection.oof_scores,
        "qwen_final_score": final_calibration_scores,
        "qwen_final_rank": rank_rows(final_calibration_scores),
    }
    calibration_results = results_from_batch(
        calibration,
        dense_batch,
        final_calibration_scores,
        calibration_features,
        config.candidate_top_k,
    )
    write_candidates(
        output_dir / "calibration_candidates.jsonl",
        calibration,
        calibration_results,
    )
    write_features_parquet(
        output_dir / "calibration_features.parquet",
        calibration,
        calibration_results,
    )

    test_scores, test_batch, test_features = score_test_split(
        test,
        retriever,
        dense_instruction,
        dense_final.metadata["weights"],
        selected_family,
        family_selection.final_configuration.metadata,
        config,
        embeddings_dir,
    )
    test_results = results_from_batch(
        test,
        test_batch,
        test_scores,
        test_features,
        config.candidate_top_k,
    )
    write_candidates(
        output_dir / "test_candidates.jsonl",
        test,
        test_results,
    )
    write_features_parquet(
        output_dir / "test_features.parquet",
        test,
        test_results,
    )

    copy_selected_query_embeddings(embeddings_dir, dense_instruction)
    experiment_rows = (
        dense_selection.fixed_results
        + two_selection.fixed_results
        + three_selection.fixed_results
    )
    write_experiment_csv(output_dir / "experiment_results.csv", experiment_rows)
    best_config = {
        "model_name": config.embedder.model_name,
        "instruction": dense_instruction,
        "dense_aggregation": dense_final.metadata["aggregation"],
        "dense_weights": dense_final.metadata["weights"],
        "selected_family": selected_family,
        "fusion": family_selection.final_configuration.metadata,
        "candidate_top_k": config.candidate_top_k,
        "selection": "deterministic 5-fold OOF by query_id modulo fold count",
    }
    write_json(output_dir / "best_config.json", best_config)
    metrics = {
        "model_name": config.embedder.model_name,
        "dense_oof": dense_selection.oof_metrics,
        "dense_bm25_oof": two_selection.oof_metrics,
        "dense_bm25_char_oof": three_selection.oof_metrics,
        "selected_family": selected_family,
        "selected_oof_metrics": family_selection.oof_metrics,
        "selected_fixed_calibration_metrics": metrics_for_scores(
            calibration,
            retriever.article_ids,
            final_calibration_scores,
            config.candidate_top_k,
        ),
        "dense_selected_by_fold": dense_selection.selected_by_fold,
        "fusion_selected_by_fold": family_selection.selected_by_fold,
        "best_config": best_config,
        "experiments": sorted(
            experiment_rows,
            key=lambda row: (
                -float(row["map_at_10"]),
                -float(row["recall_at_100"]),
                str(row["name"]),
            ),
        ),
    }
    write_json(output_dir / "metrics.json", metrics)
    print(
        json.dumps(
            {
                "model_name": metrics["model_name"],
                "dense_oof": metrics["dense_oof"],
                "dense_bm25_oof": metrics["dense_bm25_oof"],
                "dense_bm25_char_oof": metrics["dense_bm25_char_oof"],
                "selected_family": metrics["selected_family"],
                "best_config": metrics["best_config"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def load_dense_retriever(
    config: QwenPipelineConfig,
    embeddings_dir: Path,
) -> DenseRetriever:
    title_metadata = read_metadata_parquet(
        embeddings_dir / "title_metadata.parquet"
    )
    chunk_metadata = read_metadata_parquet(
        embeddings_dir / "chunk_metadata.parquet"
    )
    article_ids = [str(row["article_id"]) for row in title_metadata]
    article_positions = {
        article_id: index for index, article_id in enumerate(article_ids)
    }
    chunk_article_indices = np.asarray(
        [article_positions[str(row["article_id"])] for row in chunk_metadata],
        dtype=np.int32,
    )
    title = load_embedding(embeddings_dir / "title_embeddings.npy")
    fulltext = load_embedding(embeddings_dir / "fulltext_embeddings.npy")
    chunks = load_embedding(embeddings_dir / "chunk_embeddings.npy")
    for name, values in (
        ("title", title),
        ("fulltext", fulltext),
        ("chunk", chunks),
    ):
        if not embedding_is_normalized(values):
            raise ValueError(f"{name} embeddings are not L2-normalized")
    return DenseRetriever(
        title,
        fulltext,
        chunks,
        article_ids,
        [str(row["chunk_id"]) for row in chunk_metadata],
        chunk_article_indices,
        chunk_score_threshold=config.chunk_score_threshold,
        weighted_top3_weights=config.weighted_top3_weights,
        best_chunk_count=config.best_chunk_count,
        aggregation_weights=config.default_weights,
    )


def load_char_scores(
    records: Sequence[QueryRecord],
    article_ids: list[str],
    config: QwenPipelineConfig,
) -> tuple[np.ndarray, dict[str, np.ndarray], Any]:
    best = json.loads(
        Path(config.paths["char_best_config"]).read_text(encoding="utf-8")
    )
    retriever = CharTfidfRetriever.load(
        config.paths["char_index_dir"],
        str(best["index_variant"]),
    )
    if retriever.article_ids != article_ids:
        raise ValueError("Char TF-IDF article order differs from dense metadata")
    batch = retriever.batch_extract_features(
        [record.query_text for record in records]
    )
    weights = {
        str(name): float(value)
        for name, value in best["char_weights"].items()
    }
    return batch.combined_scores(weights), batch.feature_arrays, batch


def build_two_channel_configurations(
    dense_scores: np.ndarray,
    bm25_scores: np.ndarray,
    config: QwenPipelineConfig,
) -> list[ScoreConfiguration]:
    values: list[ScoreConfiguration] = []
    for method in config.score_fusion_methods:
        dense = normalize_for_fusion(
            dense_scores, method, config.reciprocal_rank_constant
        )
        bm25 = normalize_for_fusion(
            bm25_scores, method, config.reciprocal_rank_constant
        )
        for dense_weight in config.two_channel_dense_weights:
            scores = (
                np.float32(dense_weight) * dense
                + np.float32(1.0 - dense_weight) * bm25
            )
            values.append(
                ScoreConfiguration(
                    name=f"dense_bm25::{method}::{dense_weight:.2f}",
                    scores=scores,
                    metadata={
                        "kind": "dense_bm25",
                        "method": method,
                        "weights": {
                            "dense": dense_weight,
                            "bm25": 1.0 - dense_weight,
                            "char": 0.0,
                        },
                    },
                )
            )
    return values


def build_three_channel_configurations(
    dense_scores: np.ndarray,
    bm25_scores: np.ndarray,
    char_scores: np.ndarray,
    config: QwenPipelineConfig,
) -> list[ScoreConfiguration]:
    values: list[ScoreConfiguration] = []
    units = round(1.0 / config.three_channel_step)
    for method in config.score_fusion_methods:
        dense = normalize_for_fusion(
            dense_scores, method, config.reciprocal_rank_constant
        )
        bm25 = normalize_for_fusion(
            bm25_scores, method, config.reciprocal_rank_constant
        )
        char = normalize_for_fusion(
            char_scores, method, config.reciprocal_rank_constant
        )
        for dense_units in range(units + 1):
            for bm25_units in range(units - dense_units + 1):
                char_units = units - dense_units - bm25_units
                dense_weight = dense_units / units
                bm25_weight = bm25_units / units
                char_weight = char_units / units
                scores = (
                    np.float32(dense_weight) * dense
                    + np.float32(bm25_weight) * bm25
                    + np.float32(char_weight) * char
                )
                values.append(
                    ScoreConfiguration(
                        name=(
                            f"dense_bm25_char::{method}::"
                            f"{dense_weight:.2f}::{bm25_weight:.2f}::"
                            f"{char_weight:.2f}"
                        ),
                        scores=scores,
                        metadata={
                            "kind": "dense_bm25_char",
                            "method": method,
                            "weights": {
                                "dense": dense_weight,
                                "bm25": bm25_weight,
                                "char": char_weight,
                            },
                        },
                    )
                )
    return values


def apply_final_family(
    family: str,
    dense_scores: np.ndarray,
    bm25_scores: np.ndarray,
    char_scores: np.ndarray,
    metadata: dict[str, Any],
    config: QwenPipelineConfig,
) -> np.ndarray:
    if family == "dense":
        return dense_scores
    method = str(metadata["method"])
    weights = metadata["weights"]
    channels = {
        "dense": normalize_for_fusion(
            dense_scores, method, config.reciprocal_rank_constant
        ),
        "bm25": normalize_for_fusion(
            bm25_scores, method, config.reciprocal_rank_constant
        ),
        "char": normalize_for_fusion(
            char_scores, method, config.reciprocal_rank_constant
        ),
    }
    result = np.zeros_like(dense_scores, dtype=np.float32)
    for name, weight in weights.items():
        result += np.float32(weight) * channels[name]
    return result


def score_test_split(
    records: list[QueryRecord],
    retriever: DenseRetriever,
    instruction: str,
    dense_weights: dict[str, float],
    family: str,
    fusion_metadata: dict[str, Any],
    config: QwenPipelineConfig,
    embeddings_dir: Path,
) -> tuple[np.ndarray, DenseFeatureBatch, dict[str, np.ndarray]]:
    query_embeddings = load_embedding(
        embeddings_dir / f"test_query_embeddings_{instruction}.npy"
    )
    _validate_query_embeddings(query_embeddings, records, config)
    dense_batch = retriever.batch_features(query_embeddings)
    dense_scores = dense_batch.scores(dense_weights)
    bm25_scores, bm25_features, _ = load_bm25_score_batch(
        records,
        retriever.article_ids,
        config.paths["bm25_index_dir"],
        config.paths["bm25_best_config"],
    )
    char_scores, char_features, _ = load_char_scores(
        records, retriever.article_ids, config
    )
    final_scores = apply_final_family(
        family,
        dense_scores,
        bm25_scores,
        char_scores,
        fusion_metadata,
        config,
    )
    return final_scores, dense_batch, {
        **dense_batch.feature_arrays,
        **bm25_features,
        **char_features,
        "qwen_dense_combined_score": dense_scores,
        "qwen_final_score": final_scores,
        "qwen_final_rank": rank_rows(final_scores),
    }


def results_from_batch(
    records: Sequence[QueryRecord],
    batch: DenseFeatureBatch,
    scores: np.ndarray,
    features: dict[str, np.ndarray],
    top_k: int,
) -> dict[int, list[Any]]:
    return {
        record.query_id: batch.results_from_scores(
            index,
            scores,
            top_k,
            extra_feature_arrays=features,
        )
        for index, record in enumerate(records)
    }


def copy_selected_query_embeddings(
    embeddings_dir: Path,
    instruction: str,
) -> None:
    for split in ("calibration", "test"):
        source = (
            embeddings_dir / f"{split}_query_embeddings_{instruction}.npy"
        )
        target = embeddings_dir / f"{split}_query_embeddings.npy"
        shutil.copyfile(source, target)


def write_experiment_csv(
    path: Path,
    rows: Sequence[dict[str, Any]],
) -> None:
    fields = [
        "name",
        "kind",
        "instruction",
        "aggregation",
        "method",
        "weights",
        "map_at_10",
        "mrr_at_10",
        "recall_at_10",
        "recall_at_50",
        "recall_at_100",
        "hit_rate_at_10",
        "map_at_10_rel_1",
        "map_at_10_rel_2",
        "map_at_10_rel_3_plus",
        "cv_mean_map_at_10",
    ]
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            grouped = row["map_at_10_by_relevant_count"]
            writer.writerow(
                {
                    **{field: row.get(field, "") for field in fields},
                    "weights": json.dumps(
                        row.get("weights", {}), ensure_ascii=False
                    ),
                    "map_at_10_rel_1": grouped["1"],
                    "map_at_10_rel_2": grouped["2"],
                    "map_at_10_rel_3_plus": grouped["3+"],
                }
            )
    temporary.replace(path)


def _validate_query_embeddings(
    embeddings: np.ndarray,
    records: Sequence[QueryRecord],
    config: QwenPipelineConfig,
) -> None:
    expected = (len(records), config.embedder.embedding_dimension)
    if embeddings.shape != expected:
        raise ValueError(
            f"Query embedding shape {embeddings.shape} does not match {expected}"
        )
    if not embedding_is_normalized(embeddings):
        raise ValueError("Query embeddings are not L2-normalized")


if __name__ == "__main__":
    raise SystemExit(main())

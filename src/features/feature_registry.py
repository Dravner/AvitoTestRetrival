from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable


@dataclass(frozen=True, slots=True)
class FeatureDefinition:
    name: str
    source: str
    dtype: str
    direction: str
    has_nan: bool
    missing_fill: float | int | bool
    requires_oof: bool
    artifact_version: str
    available: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class FeatureRegistry:
    def __init__(self, definitions: Iterable[FeatureDefinition]) -> None:
        self.definitions = list(definitions)
        names = [definition.name for definition in self.definitions]
        if len(names) != len(set(names)):
            raise ValueError("Feature registry contains duplicate names")

    @property
    def feature_names(self) -> list[str]:
        return [definition.name for definition in self.definitions]

    def by_name(self) -> dict[str, FeatureDefinition]:
        return {
            definition.name: definition
            for definition in self.definitions
        }

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(target.suffix + ".tmp")
        temporary.write_text(
            json.dumps(
                {
                    "feature_count": len(self.definitions),
                    "features": [
                        definition.to_dict()
                        for definition in self.definitions
                    ],
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        temporary.replace(target)


def default_feature_registry() -> FeatureRegistry:
    values: list[FeatureDefinition] = []

    def add(
        name: str,
        source: str,
        *,
        dtype: str = "float32",
        direction: str = "higher_is_better",
        fill: float | int | bool = 0.0,
        oof: bool = False,
        version: str = "v1",
        available: bool = True,
    ) -> None:
        values.append(
            FeatureDefinition(
                name=name,
                source=source,
                dtype=dtype,
                direction=direction,
                has_nan=False,
                missing_fill=fill,
                requires_oof=oof,
                artifact_version=version,
                available=available,
            )
        )

    for name in (
        "bm25_title_score",
        "bm25_fulltext_score",
        "bm25_chunk_max",
        "bm25_chunk_second",
        "bm25_chunk_mean_top3",
        "bm25_chunk_context_max",
        "bm25_chunk_count_above_threshold",
        "bm25_combined_score",
    ):
        add(name, "bm25", version="bm25-plus-v1")
    for name in (
        "bm25_title_rank",
        "bm25_fulltext_rank",
        "bm25_chunk_rank",
        "bm25_combined_rank",
    ):
        add(
            name,
            "bm25",
            direction="lower_is_better",
            fill=794,
            version="bm25-plus-v1",
        )
    for name in (
        "char_title_score",
        "char_fulltext_score",
        "char_chunk_max",
        "char_chunk_second",
        "char_chunk_mean_top3",
        "char_chunk_context_max",
        "char_chunk_count_above_threshold",
        "char_combined_score",
    ):
        add(name, "char_tfidf", version="char-tfidf-v1")
    for name in (
        "char_title_rank",
        "char_fulltext_rank",
        "char_chunk_rank",
        "char_combined_rank",
    ):
        add(
            name,
            "char_tfidf",
            direction="lower_is_better",
            fill=794,
            version="char-tfidf-v1",
        )
    for name in (
        "qwen_title_cosine",
        "qwen_fulltext_cosine",
        "qwen_chunk_max",
        "qwen_chunk_second",
        "qwen_chunk_third",
        "qwen_chunk_mean_top3",
        "qwen_chunk_weighted_top3",
        "qwen_chunk_margin",
        "qwen_chunk_count_above_threshold",
        "qwen_dense_combined_score",
        "qwen_final_score",
    ):
        add(name, "qwen_dense", version="qwen-embedding-06b-v1")
    for name in (
        "qwen_title_rank",
        "qwen_fulltext_rank",
        "qwen_chunk_rank",
        "qwen_final_rank",
    ):
        add(
            name,
            "qwen_dense",
            direction="lower_is_better",
            fill=794,
            version="qwen-embedding-06b-v1",
        )
    for name in (
        "bge_sparse_score",
        "bge_multivector_score",
    ):
        add(name, "bge_m3", available=False, version="unavailable")
    for name in ("bge_sparse_rank", "bge_multivector_rank"):
        add(
            name,
            "bge_m3",
            direction="lower_is_better",
            fill=794,
            available=False,
            version="unavailable",
        )
    for name in (
        "selected_centroid_score",
        "centroid_qwen_score",
        "centroid_char_score",
        "centroid_word_score",
        "centroid_combined_score",
        "centroid_qwen_global_similarity",
        "centroid_qwen_prototype_margin",
    ):
        add(name, "centroids", oof=True, version="centroids-v1")
    add(
        "selected_centroid_rank",
        "centroids",
        direction="lower_is_better",
        fill=794,
        oof=True,
        version="centroids-v1",
    )
    for name in (
        "selected_knn_score",
        "knn_article_score",
        "knn_max_voter_similarity",
        "knn_mean_voter_similarity",
        "knn_voter_count",
        "knn_global_nearest_similarity",
        "knn_article_score_margin",
    ):
        add(name, "query_knn", oof=True, version="query-knn-v1")
    add(
        "selected_knn_rank",
        "query_knn",
        direction="lower_is_better",
        fill=794,
        oof=True,
        version="query-knn-v1",
    )
    for name in (
        "selected_lp_score",
        "lp_article_score",
        "lp_confidence",
        "lp_entropy",
        "lp_margin",
        "lp_global_nearest_similarity",
        "all_supervised_score",
        "retrieval_supervised_score",
    ):
        add(name, "label_propagation", oof=True, version="label-propagation-v1")
    for name in (
        "selected_lp_rank",
        "all_supervised_rank",
        "retrieval_supervised_rank",
    ):
        add(
            name,
            "label_propagation",
            direction="lower_is_better",
            fill=794,
            oof=True,
            version="label-propagation-v1",
        )
    for name, source in (
        ("candidate_baseline_score", "candidate_pool"),
        ("previous_final_score", "retrieval_supervised"),
        ("retrieval_rrf_score", "candidate_pool"),
        ("supervised_rrf_score", "candidate_pool"),
        ("channel_count", "candidate_pool"),
        ("retrieval_channel_count", "candidate_pool"),
        ("supervised_channel_count", "candidate_pool"),
        ("candidate_rank", "candidate_pool"),
        ("query_length_tokens", "query_structure"),
        ("query_length_chars", "query_structure"),
        ("query_placeholder_count", "query_structure"),
        ("article_length_tokens", "article_structure"),
        ("article_length_chars", "article_structure"),
        ("article_chunk_count", "article_structure"),
        ("article_block_count", "article_structure"),
        ("article_outgoing_link_count", "article_structure"),
        ("article_incoming_link_count", "article_structure"),
        ("article_section_count", "article_structure"),
        ("same_title_candidate_count", "article_structure"),
        ("links_to_candidate_count", "article_structure"),
        ("article_frequency_train_fold", "train_fold_prior"),
        ("article_frequency_log1p", "train_fold_prior"),
        ("bm25_relevant_chunk_count", "retrieval_structure"),
        ("char_relevant_chunk_count", "retrieval_structure"),
        ("qwen_relevant_chunk_count", "retrieval_structure"),
    ):
        direction = (
            "lower_is_better"
            if name == "candidate_rank"
            else "higher_is_better"
        )
        add(
            name,
            source,
            direction=direction,
            fill=794 if name == "candidate_rank" else 0,
            oof=(
                source == "train_fold_prior"
                or name
                in {
                    "candidate_baseline_score",
                    "previous_final_score",
                    "supervised_rrf_score",
                    "channel_count",
                    "supervised_channel_count",
                }
            ),
            version="ltr-derived-v1",
        )
    for name in (
        "bm25_title_rr",
        "bm25_fulltext_rr",
        "bm25_chunk_rr",
        "char_title_rr",
        "char_fulltext_rr",
        "char_chunk_rr",
        "qwen_title_rr",
        "qwen_fulltext_rr",
        "qwen_chunk_rr",
        "centroid_rr",
        "knn_rr",
        "lp_rr",
        "previous_final_rr",
    ):
        add(
            name,
            "reciprocal_rank",
            oof=name
            in {
                "centroid_rr",
                "knn_rr",
                "lp_rr",
                "previous_final_rr",
            },
            version="ltr-derived-v1",
        )
    return FeatureRegistry(values)

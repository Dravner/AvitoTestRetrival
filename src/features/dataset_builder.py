from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.features.feature_registry import FeatureRegistry
from src.retrieval.evaluation import QueryRecord
from src.retrieval.candidate_pool import (
    CandidatePoolRecord,
    load_candidate_pools,
)
from src.data.corpus_io import load_articles, load_chunks


IDENTIFIER_COLUMNS = {
    "query_id",
    "article_id",
    "label",
    "group_id",
    "fold_id",
}


def build_ltr_frame(
    *,
    records: Sequence[QueryRecord],
    pools_path: str | Path,
    folds: pd.DataFrame | None,
    fold_column: str | None,
    retrieval_path: str | Path,
    centroid_path: str | Path,
    knn_path: str | Path,
    propagation_path: str | Path,
    articles_path: str | Path,
    chunks_path: str | Path,
    links_path: str | Path,
    registry: FeatureRegistry,
    article_count: int,
    frequency_records: Sequence[QueryRecord] | None = None,
) -> pd.DataFrame:
    pools = load_candidate_pools(pools_path)
    base = candidate_frame(records, pools)
    if folds is not None and fold_column is not None:
        base = base.merge(
            folds[["query_id", fold_column]],
            on="query_id",
            how="left",
            validate="many_to_one",
        ).rename(columns={fold_column: "fold_id"})
    else:
        base["fold_id"] = -1

    retrieval_columns = [
        name
        for name in registry.feature_names
        if name.startswith(("bm25_", "char_", "qwen_"))
        and not name.endswith("_rr")
    ]
    base = merge_features(
        base, retrieval_path, retrieval_columns
    )
    base = merge_features(
        base,
        centroid_path,
        [
            name
            for name in registry.feature_names
            if name.startswith("centroid_")
            or name.startswith("selected_centroid")
        ],
    )
    base = merge_features(
        base,
        knn_path,
        [
            name
            for name in registry.feature_names
            if name.startswith("knn_")
            or name.startswith("selected_knn")
        ],
    )
    base = merge_features(
        base,
        propagation_path,
        [
            name
            for name in registry.feature_names
            if name.startswith("lp_")
            or name.startswith("selected_lp")
            or name.startswith("all_supervised")
            or name.startswith("retrieval_supervised")
        ],
    )
    base = add_structural_features(
        base,
        records=records,
        articles_path=articles_path,
        chunks_path=chunks_path,
        links_path=links_path,
    )
    base = add_train_fold_frequency(
        base,
        records if frequency_records is None else frequency_records,
    )
    base = add_reciprocal_ranks(base, article_count)
    for name in (
        "bge_sparse_score",
        "bge_multivector_score",
    ):
        base[name] = np.float32(0.0)
    for name in ("bge_sparse_rank", "bge_multivector_rank"):
        base[name] = np.int32(article_count + 1)
    definitions = registry.by_name()
    for name in registry.feature_names:
        definition = definitions[name]
        if name not in base:
            base[name] = definition.missing_fill
        base[name] = base[name].fillna(definition.missing_fill)
        if definition.dtype == "bool":
            base[name] = base[name].astype(bool)
        elif definition.dtype.startswith("float"):
            base[name] = base[name].astype(np.float32)
        elif definition.dtype.startswith("int"):
            base[name] = base[name].astype(np.int32)
        if base[name].isna().any():
            raise AssertionError(f"NaN remains in feature {name}")
    base = base.copy()
    base["group_id"] = base["query_id"].astype(np.int64)
    base["label"] = base["label"].astype(np.int8)
    base["fold_id"] = base["fold_id"].astype(np.int16)
    base = base[
        [
            "query_id",
            "article_id",
            "label",
            "group_id",
            "fold_id",
            *registry.feature_names,
        ]
    ].sort_values(
        ["query_id", "candidate_rank", "article_id"],
        kind="stable",
    )
    assert_all_positives(base, records)
    assert_group_integrity(base)
    return base.reset_index(drop=True)


def candidate_frame(
    records: Sequence[QueryRecord],
    pools: Sequence[CandidatePoolRecord],
) -> pd.DataFrame:
    record_by_id = {record.query_id: record for record in records}
    rows: list[dict[str, Any]] = []
    for pool in pools:
        record = record_by_id[int(pool.query_id)]
        relevant = set(record.ground_truth)
        present: set[str] = set()
        for rank, candidate in enumerate(pool.candidates, start=1):
            present.add(candidate.article_id)
            sources = set(candidate.sources)
            rows.append(
                {
                    "query_id": int(pool.query_id),
                    "article_id": candidate.article_id,
                    "label": int(candidate.article_id in relevant),
                    "candidate_rank": rank,
                    "candidate_baseline_score": candidate.baseline_score,
                    "previous_final_score": candidate.scores.get(
                        "supervised_final", 0.0
                    ),
                    "retrieval_rrf_score": rrf_for_sources(
                        candidate.ranks,
                        {
                            "bm25",
                            "char",
                            "qwen_dense",
                            "bge_sparse",
                            "bge_multivector",
                        },
                    ),
                    "supervised_rrf_score": rrf_for_sources(
                        candidate.ranks,
                        {
                            "centroid",
                            "knn",
                            "label_propagation",
                            "supervised_final",
                        },
                    ),
                    "channel_count": len(sources),
                    "retrieval_channel_count": len(
                        sources
                        & {
                            "bm25",
                            "char",
                            "qwen_dense",
                            "bge_sparse",
                            "bge_multivector",
                        }
                    ),
                    "supervised_channel_count": len(
                        sources
                        & {
                            "centroid",
                            "knn",
                            "label_propagation",
                            "supervised_final",
                        }
                    ),
                }
            )
        for article_id in sorted(relevant - present):
            rows.append(
                {
                    "query_id": int(pool.query_id),
                    "article_id": article_id,
                    "label": 1,
                    "candidate_rank": len(pool.candidates) + 1,
                    "candidate_baseline_score": 0.0,
                    "previous_final_score": 0.0,
                    "retrieval_rrf_score": 0.0,
                    "supervised_rrf_score": 0.0,
                    "channel_count": 0,
                    "retrieval_channel_count": 0,
                    "supervised_channel_count": 0,
                }
            )
    return pd.DataFrame(rows)


def merge_features(
    base: pd.DataFrame,
    path: str | Path,
    columns: Iterable[str],
) -> pd.DataFrame:
    source = Path(path)
    requested = list(dict.fromkeys(columns))
    if not source.exists() or not requested:
        return base
    available = set(pq.read_schema(source).names)
    selected = [
        name for name in requested if name in available
    ]
    if not selected:
        return base
    frame = pq.read_table(
        source,
        columns=["query_id", "article_id", *selected],
    ).to_pandas()
    overlapping = [
        name for name in selected if name in base.columns
    ]
    if overlapping:
        base = base.drop(columns=overlapping)
    return base.merge(
        frame,
        on=["query_id", "article_id"],
        how="left",
        validate="one_to_one",
    )


def add_structural_features(
    frame: pd.DataFrame,
    *,
    records: Sequence[QueryRecord],
    articles_path: str | Path,
    chunks_path: str | Path,
    links_path: str | Path,
) -> pd.DataFrame:
    articles = load_articles(articles_path)
    chunks = load_chunks(chunks_path)
    chunk_counts = Counter(
        str(chunk["article_id"]) for chunk in chunks
    )
    links_value = json.loads(Path(links_path).read_text(encoding="utf-8"))
    incoming: Counter[str] = Counter()
    outgoing: dict[str, set[str]] = {}
    for article_id, targets in links_value.items():
        target_set = {
            str(
                value.get("article_id")
                if isinstance(value, dict)
                else value
            )
            for value in targets
            if (
                not isinstance(value, dict)
                or value.get("article_id") is not None
            )
        }
        outgoing[str(article_id)] = target_set
        incoming.update(target_set)
    article_rows = []
    for article_id, article in articles.items():
        text = str(article.get("clean_text", ""))
        article_rows.append(
            {
                "article_id": article_id,
                "article_length_tokens": len(text.split()),
                "article_length_chars": len(text),
                "article_chunk_count": chunk_counts[article_id],
                "article_block_count": len(article.get("blocks", [])),
                "article_outgoing_link_count": len(
                    outgoing.get(article_id, set())
                ),
                "article_incoming_link_count": incoming[article_id],
                "article_section_count": len(
                    article.get("section_headings", [])
                ),
                "_normalized_title": normalize_title(
                    str(article.get("title", ""))
                ),
            }
        )
    frame = frame.merge(
        pd.DataFrame(article_rows),
        on="article_id",
        how="left",
        validate="many_to_one",
    )
    queries = pd.DataFrame(
        [
            {
                "query_id": record.query_id,
                "query_length_tokens": len(record.query_text.split()),
                "query_length_chars": len(record.query_text),
                "query_placeholder_count": len(
                    re.findall(r"<[A-Z][A-Z0-9_]*>", record.query_text)
                ),
            }
            for record in records
        ]
    )
    frame = frame.merge(
        queries,
        on="query_id",
        how="left",
        validate="many_to_one",
    )
    frame["same_title_candidate_count"] = (
        frame.groupby(["query_id", "_normalized_title"])["article_id"]
        .transform("count")
        .sub(1)
        .clip(lower=0)
    )
    candidate_sets = {
        int(query_id): set(group["article_id"].astype(str))
        for query_id, group in frame.groupby("query_id", sort=False)
    }
    frame["links_to_candidate_count"] = [
        len(
            outgoing.get(str(article_id), set())
            & candidate_sets[int(query_id)]
        )
        for query_id, article_id in zip(
            frame["query_id"], frame["article_id"], strict=True
        )
    ]
    frame = frame.drop(columns=["_normalized_title"])
    frame["bm25_relevant_chunk_count"] = frame.get(
        "bm25_chunk_count_above_threshold", 0
    )
    frame["char_relevant_chunk_count"] = frame.get(
        "char_chunk_count_above_threshold", 0
    )
    frame["qwen_relevant_chunk_count"] = frame.get(
        "qwen_chunk_count_above_threshold", 0
    )
    return frame


def add_train_fold_frequency(
    frame: pd.DataFrame,
    records: Sequence[QueryRecord],
) -> pd.DataFrame:
    full = Counter(
        article_id
        for record in records
        for article_id in record.ground_truth
    )
    if (frame["fold_id"] < 0).all():
        frame["article_frequency_train_fold"] = frame["article_id"].map(
            full
        ).fillna(0)
    else:
        fold_labels: dict[int, Counter[str]] = {}
        query_fold = (
            frame[["query_id", "fold_id"]]
            .drop_duplicates()
            .set_index("query_id")["fold_id"]
            .to_dict()
        )
        for record in records:
            fold = int(query_fold[record.query_id])
            fold_labels.setdefault(fold, Counter()).update(
                record.ground_truth
            )
        frame["article_frequency_train_fold"] = [
            full[str(article_id)]
            - fold_labels[int(fold_id)][str(article_id)]
            for article_id, fold_id in zip(
                frame["article_id"], frame["fold_id"], strict=True
            )
        ]
    frame["article_frequency_log1p"] = np.log1p(
        frame["article_frequency_train_fold"].astype(np.float32)
    )
    return frame


def add_reciprocal_ranks(
    frame: pd.DataFrame, article_count: int
) -> pd.DataFrame:
    mapping = {
        "bm25_title_rr": "bm25_title_rank",
        "bm25_fulltext_rr": "bm25_fulltext_rank",
        "bm25_chunk_rr": "bm25_chunk_rank",
        "char_title_rr": "char_title_rank",
        "char_fulltext_rr": "char_fulltext_rank",
        "char_chunk_rr": "char_chunk_rank",
        "qwen_title_rr": "qwen_title_rank",
        "qwen_fulltext_rr": "qwen_fulltext_rank",
        "qwen_chunk_rr": "qwen_chunk_rank",
        "centroid_rr": "selected_centroid_rank",
        "knn_rr": "selected_knn_rank",
        "lp_rr": "selected_lp_rank",
        "previous_final_rr": "retrieval_supervised_rank",
    }
    for output, rank_name in mapping.items():
        rank = (
            frame[rank_name]
            if rank_name in frame
            else pd.Series(article_count + 1, index=frame.index)
        ).fillna(article_count + 1)
        frame[output] = 1.0 / (60.0 + rank.astype(np.float32))
    return frame


def assert_all_positives(
    frame: pd.DataFrame,
    records: Sequence[QueryRecord],
) -> None:
    positives = {
        int(query_id): set(
            group.loc[group["label"] == 1, "article_id"].astype(str)
        )
        for query_id, group in frame.groupby("query_id", sort=False)
    }
    for record in records:
        missing = set(record.ground_truth) - positives.get(
            record.query_id, set()
        )
        if missing:
            raise AssertionError(
                f"Missing positives for query {record.query_id}: {missing}"
            )


def assert_group_integrity(frame: pd.DataFrame) -> None:
    counts = frame.groupby("query_id")["group_id"].nunique()
    if not (counts == 1).all():
        raise AssertionError("One query maps to multiple group IDs")
    reverse = frame.groupby("group_id")["query_id"].nunique()
    if not (reverse == 1).all():
        raise AssertionError("One group ID maps to multiple queries")


def rrf_for_sources(
    ranks: dict[str, int], sources: set[str]
) -> float:
    return float(
        sum(
            1.0 / (60.0 + int(rank))
            for source, rank in ranks.items()
            if source in sources and int(rank) > 0
        )
    )


def normalize_title(value: str) -> str:
    return re.sub(r"\s+", " ", value.lower()).strip()

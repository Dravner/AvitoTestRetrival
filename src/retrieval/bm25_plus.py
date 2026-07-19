from __future__ import annotations

import json
import math
import pickle
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

from src.retrieval.article_score_aggregation import (
    AggregationConfig,
    SearchResult,
    rank_feature_values,
)
from src.retrieval.lexical_tokenizer import LexicalTokenizer, TokenizerConfig


@dataclass(frozen=True, slots=True)
class BM25Config:
    k1: float = 1.5
    b: float = 0.75
    delta: float = 1.0
    min_document_frequency: int = 1
    idf_mode: str = "lucene"
    top_k: int = 100

    def __post_init__(self) -> None:
        if self.k1 < 0:
            raise ValueError("k1 must be non-negative")
        if not 0 <= self.b <= 1:
            raise ValueError("b must be between 0 and 1")
        if self.delta < 0:
            raise ValueError("delta must be non-negative")
        if self.min_document_frequency < 1:
            raise ValueError("min_document_frequency must be positive")
        if self.idf_mode not in {"lucene", "robertson", "atire"}:
            raise ValueError("idf_mode must be lucene, robertson, or atire")
        if self.top_k < 1:
            raise ValueError("top_k must be positive")

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "BM25Config":
        return cls(**values)


@dataclass(slots=True)
class ScoredDocument:
    doc_id: str
    score: float
    rank: int


class BM25PlusIndex:
    """Small deterministic inverted index supporting BM25 and BM25+."""

    def __init__(self, config: BM25Config | None = None) -> None:
        self.config = config or BM25Config()
        self.doc_ids: list[str] = []
        self.doc_lengths: list[int] = []
        self.average_document_length: float = 0.0
        self.postings: dict[str, list[tuple[int, int]]] = {}
        self.document_frequencies: dict[str, int] = {}
        self.idf_values: dict[str, float] = {}

    def fit(self, documents: Iterable[tuple[str, list[str]]]) -> None:
        term_postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.doc_ids = []
        self.doc_lengths = []

        for doc_index, (doc_id, tokens) in enumerate(documents):
            token_list = list(tokens)
            self.doc_ids.append(str(doc_id))
            self.doc_lengths.append(len(token_list))
            for term, frequency in sorted(Counter(token_list).items()):
                term_postings[term].append((doc_index, frequency))

        document_count = len(self.doc_ids)
        self.average_document_length = (
            sum(self.doc_lengths) / document_count if document_count else 0.0
        )
        self.postings = {}
        self.document_frequencies = {}
        self.idf_values = {}
        for term in sorted(term_postings):
            posting = term_postings[term]
            document_frequency = len(posting)
            if document_frequency < self.config.min_document_frequency:
                continue
            self.postings[term] = posting
            self.document_frequencies[term] = document_frequency
            self.idf_values[term] = self._idf(document_count, document_frequency)

    def search(
        self,
        query_tokens: Iterable[str],
        top_k: int | None = None,
        *,
        use_bm25_plus: bool = True,
        delta_override: float | None = None,
    ) -> list[ScoredDocument]:
        scores = self.score(
            query_tokens,
            use_bm25_plus=use_bm25_plus,
            delta_override=delta_override,
        )
        limit = top_k or self.config.top_k
        ranked = sorted(
            scores.items(),
            key=lambda item: (-item[1], _sortable_id(self.doc_ids[item[0]])),
        )[:limit]
        return [
            ScoredDocument(
                doc_id=self.doc_ids[doc_index],
                score=float(score),
                rank=rank,
            )
            for rank, (doc_index, score) in enumerate(ranked, start=1)
        ]

    def score(
        self,
        query_tokens: Iterable[str],
        *,
        use_bm25_plus: bool = True,
        delta_override: float | None = None,
    ) -> dict[int, float]:
        if not self.doc_ids:
            return {}
        query_frequencies = Counter(query_tokens)
        scores: dict[int, float] = defaultdict(float)
        average_length = self.average_document_length or 1.0
        delta = (
            self.config.delta if delta_override is None else float(delta_override)
        ) if use_bm25_plus else 0.0

        for term, query_frequency in query_frequencies.items():
            postings = self.postings.get(term)
            if not postings:
                continue
            idf = self.idf_values[term]
            for doc_index, term_frequency in postings:
                document_length = self.doc_lengths[doc_index]
                length_norm = 1.0 - self.config.b + (
                    self.config.b * document_length / average_length
                )
                denominator = term_frequency + self.config.k1 * length_norm
                saturated_tf = (
                    term_frequency * (self.config.k1 + 1.0) / denominator
                    if denominator
                    else 0.0
                )
                scores[doc_index] += (
                    query_frequency * idf * (saturated_tf + delta)
                )
        return dict(scores)

    def _idf(self, document_count: int, document_frequency: int) -> float:
        if self.config.idf_mode == "lucene":
            return math.log(
                1.0
                + (document_count - document_frequency + 0.5)
                / (document_frequency + 0.5)
            )
        if self.config.idf_mode == "robertson":
            return math.log(
                (document_count - document_frequency + 0.5)
                / (document_frequency + 0.5)
            )
        return math.log(document_count / document_frequency)


class BM25PlusRetriever:
    """Article retriever backed by title, fulltext, and chunk indexes."""

    INDEX_NAMES = ("title", "fulltext", "chunk", "chunk_context")

    def __init__(
        self,
        tokenizer: LexicalTokenizer,
        bm25_config: BM25Config,
        aggregation_config: AggregationConfig | None = None,
        *,
        use_bm25_plus: bool = True,
    ) -> None:
        self.tokenizer = tokenizer
        self.bm25_config = bm25_config
        self.aggregation_config = aggregation_config or AggregationConfig()
        self.use_bm25_plus = use_bm25_plus
        self.delta_override: float | None = None
        self.indexes = {
            name: BM25PlusIndex(bm25_config)
            for name in self.INDEX_NAMES
        }
        self.article_ids: list[str] = []
        self.chunk_to_article: dict[str, str] = {}

    def fit(
        self,
        articles: Iterable[dict[str, Any]],
        chunks: Iterable[dict[str, Any]],
    ) -> None:
        article_rows = sorted(
            list(articles),
            key=lambda row: _sortable_id(str(row["article_id"])),
        )
        chunk_rows = sorted(
            list(chunks),
            key=lambda row: str(row["chunk_id"]),
        )
        self.article_ids = [str(row["article_id"]) for row in article_rows]
        self.chunk_to_article = {
            str(row["chunk_id"]): str(row["article_id"])
            for row in chunk_rows
        }

        self.indexes["title"].fit(
            (
                str(row["article_id"]),
                self.tokenizer.tokenize(str(row.get("title", ""))),
            )
            for row in article_rows
        )
        self.indexes["fulltext"].fit(
            (
                str(row["article_id"]),
                self.tokenizer.tokenize(str(row.get("clean_text", ""))),
            )
            for row in article_rows
        )
        self.indexes["chunk"].fit(
            (
                str(row["chunk_id"]),
                self.tokenizer.tokenize(str(row.get("text", ""))),
            )
            for row in chunk_rows
        )
        self.indexes["chunk_context"].fit(
            (
                str(row["chunk_id"]),
                self.tokenizer.tokenize(str(row.get("text_with_context", ""))),
            )
            for row in chunk_rows
        )

    def search(self, query: str, top_k: int) -> list[SearchResult]:
        article_features, best_chunk_ids = self.extract_features(query)
        return rank_feature_values(
            article_features,
            self.aggregation_config.weights,
            best_chunk_ids,
            top_k,
        )

    def extract_features(
        self,
        query: str,
    ) -> tuple[
        dict[str, dict[str, float | int]],
        dict[str, list[str]],
    ]:
        tokens = self.tokenizer.tokenize(query)
        title_scores = self._document_score_map("title", tokens)
        fulltext_scores = self._document_score_map("fulltext", tokens)
        chunk_scores = self._document_score_map("chunk", tokens)
        context_scores = self._document_score_map("chunk_context", tokens)

        title_ranks = _score_ranks(title_scores)
        fulltext_ranks = _score_ranks(fulltext_scores)
        chunk_features, best_chunk_ids = self._aggregate_chunks(chunk_scores)
        context_features, _ = self._aggregate_chunks(context_scores)
        chunk_ranks = _score_ranks(
            {
                article_id: float(values["max"])
                for article_id, values in chunk_features.items()
            }
        )
        context_ranks = _score_ranks(
            {
                article_id: float(values["max"])
                for article_id, values in context_features.items()
            }
        )

        missing_rank = len(self.article_ids) + 1
        features: dict[str, dict[str, float | int]] = {}
        for article_id in self.article_ids:
            article_chunk = chunk_features.get(article_id, _empty_chunk_features())
            article_context = context_features.get(
                article_id,
                _empty_chunk_features(),
            )
            features[article_id] = {
                "bm25_title_score": title_scores.get(article_id, 0.0),
                "bm25_fulltext_score": fulltext_scores.get(article_id, 0.0),
                "bm25_chunk_max": article_chunk["max"],
                "bm25_chunk_second": article_chunk["second"],
                "bm25_chunk_mean_top3": article_chunk["mean_top3"],
                "bm25_chunk_count_above_threshold": article_chunk["count_above"],
                "bm25_chunk_context_max": article_context["max"],
                "bm25_chunk_context_second": article_context["second"],
                "bm25_chunk_context_mean_top3": article_context["mean_top3"],
                "title_rank": title_ranks.get(article_id, missing_rank),
                "fulltext_rank": fulltext_ranks.get(article_id, missing_rank),
                "chunk_rank": chunk_ranks.get(article_id, missing_rank),
                "chunk_context_rank": context_ranks.get(article_id, missing_rank),
            }
        return features, best_chunk_ids

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(target.suffix + ".tmp")
        with temporary.open("wb") as stream:
            pickle.dump(self, stream, protocol=4)
        temporary.replace(target)

    @classmethod
    def load(cls, path: str | Path) -> "BM25PlusRetriever":
        with Path(path).open("rb") as stream:
            value = pickle.load(stream)
        if not isinstance(value, cls):
            raise TypeError(f"Unexpected index type in {path}")
        return value

    def manifest(self) -> dict[str, Any]:
        return {
            "article_count": len(self.article_ids),
            "chunk_count": len(self.chunk_to_article),
            "tokenizer": asdict(self.tokenizer.config),
            "bm25": asdict(self.bm25_config),
            "aggregation": asdict(self.aggregation_config),
            "indexes": {
                name: {
                    "document_count": len(index.doc_ids),
                    "vocabulary_size": len(index.postings),
                    "average_document_length": index.average_document_length,
                }
                for name, index in self.indexes.items()
            },
        }

    def _document_score_map(
        self,
        index_name: str,
        tokens: list[str],
    ) -> dict[str, float]:
        index = self.indexes[index_name]
        scores = index.score(
            tokens,
            use_bm25_plus=self.use_bm25_plus,
            delta_override=self.delta_override,
        )
        return {
            index.doc_ids[doc_index]: float(score)
            for doc_index, score in scores.items()
        }

    def _aggregate_chunks(
        self,
        chunk_scores: dict[str, float],
    ) -> tuple[
        dict[str, dict[str, float | int]],
        dict[str, list[str]],
    ]:
        grouped: dict[str, list[tuple[float, str]]] = defaultdict(list)
        for chunk_id, score in chunk_scores.items():
            article_id = self.chunk_to_article[chunk_id]
            grouped[article_id].append((score, chunk_id))

        features: dict[str, dict[str, float | int]] = {}
        best_ids: dict[str, list[str]] = {}
        for article_id, values in grouped.items():
            ranked = sorted(values, key=lambda item: (-item[0], item[1]))
            top_scores = [score for score, _ in ranked[:3]]
            features[article_id] = {
                "max": top_scores[0] if top_scores else 0.0,
                "second": top_scores[1] if len(top_scores) > 1 else 0.0,
                "mean_top3": sum(top_scores) / len(top_scores) if top_scores else 0.0,
                "count_above": sum(
                    score >= self.aggregation_config.chunk_score_threshold
                    for score, _ in ranked
                ),
            }
            best_ids[article_id] = [
                chunk_id
                for _, chunk_id in ranked[
                    : self.aggregation_config.best_chunk_count
                ]
            ]
        return features, best_ids


def save_manifest(path: str | Path, value: dict[str, Any]) -> None:
    target = Path(path)
    temporary = target.with_suffix(target.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")
    temporary.replace(target)


def _score_ranks(scores: dict[str, float]) -> dict[str, int]:
    ranked = sorted(
        scores.items(),
        key=lambda item: (-item[1], _sortable_id(item[0])),
    )
    return {
        doc_id: rank
        for rank, (doc_id, _) in enumerate(ranked, start=1)
    }


def _empty_chunk_features() -> dict[str, float | int]:
    return {
        "max": 0.0,
        "second": 0.0,
        "mean_top3": 0.0,
        "count_above": 0,
    }


def _sortable_id(value: str) -> tuple[int, int | str]:
    return (0, int(value)) if value.isdigit() else (1, value)

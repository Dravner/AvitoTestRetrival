from __future__ import annotations

import html
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import joblib
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

from src.retrieval.article_score_aggregation import SearchResult

PLACEHOLDER_RE = re.compile(r"<[A-Z][A-Z0-9_:-]*>")
SPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True, slots=True)
class CharNormalizationConfig:
    lowercase: bool = True
    normalize_yo: bool = True
    preserve_placeholders: bool = True
    preserve_numbers: bool = True


@dataclass(frozen=True, slots=True)
class CharTfidfConfig:
    name: str = "char_wb_2_5"
    analyzer: str = "char_wb"
    ngram_range: tuple[int, int] = (2, 5)
    sublinear_tf: bool = False
    min_df: int | float = 1
    max_features: int | None = 120000

    def __post_init__(self) -> None:
        if self.analyzer not in {"char", "char_wb"}:
            raise ValueError("analyzer must be char or char_wb")
        if not (1 <= self.ngram_range[0] <= self.ngram_range[1]):
            raise ValueError("Invalid ngram_range")
        if isinstance(self.min_df, int) and self.min_df < 1:
            raise ValueError("Integer min_df must be positive")
        if self.max_features is not None and self.max_features < 1:
            raise ValueError("max_features must be positive or None")

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "CharTfidfConfig":
        data = dict(values)
        data["ngram_range"] = tuple(data.get("ngram_range", (2, 5)))
        return cls(**data)


@dataclass(frozen=True, slots=True)
class CharAggregationConfig:
    chunk_score_threshold: float = 0.15
    best_chunk_count: int = 3
    weights: dict[str, float] | None = None

    def resolved_weights(self) -> dict[str, float]:
        return self.weights or {
            "char_title_score": 0.35,
            "char_fulltext_score": 0.25,
            "char_chunk_max": 0.8,
            "char_chunk_second": 0.1,
            "char_chunk_mean_top3": 0.1,
        }


class CharTextNormalizer:
    """Mild text normalization while preserving punctuation and placeholders."""

    def __init__(self, config: CharNormalizationConfig | None = None) -> None:
        self.config = config or CharNormalizationConfig()

    def __call__(self, text: str | None) -> str:
        value = "" if text is None else str(text)
        placeholders: dict[str, str] = {}

        def protect(match: re.Match[str]) -> str:
            sentinel = f"PLACEHOLDERCHAR{len(placeholders)}TOKEN"
            placeholders[sentinel] = match.group(0)
            return sentinel

        if self.config.preserve_placeholders:
            value = PLACEHOLDER_RE.sub(protect, value)
        value = html.unescape(value)
        value = value.replace("\xa0", " ").replace("\u200b", " ")
        value = SPACE_RE.sub(" ", value).strip()
        if self.config.lowercase:
            value = value.lower()
        if self.config.normalize_yo:
            value = value.replace("ё", "е").replace("Ё", "Е")
        if not self.config.preserve_numbers:
            value = re.sub(r"\d+", " ", value)
            value = SPACE_RE.sub(" ", value).strip()
        for sentinel, placeholder in placeholders.items():
            value = value.replace(sentinel, placeholder)
            value = value.replace(sentinel.lower(), placeholder)
        return value


@dataclass(slots=True)
class BatchCharFeatures:
    article_ids: list[str]
    query_texts: list[str]
    feature_arrays: dict[str, np.ndarray]
    best_chunk_ids: list[list[list[str]]]

    @property
    def query_count(self) -> int:
        return len(self.query_texts)

    @property
    def article_count(self) -> int:
        return len(self.article_ids)

    def combined_scores(self, weights: dict[str, float]) -> np.ndarray:
        result = np.zeros(
            (self.query_count, self.article_count),
            dtype=np.float32,
        )
        for feature_name, weight in weights.items():
            values = self.feature_arrays.get(feature_name)
            if values is not None:
                result += values * np.float32(weight)
        return result

    def rank_results(
        self,
        query_index: int,
        weights: dict[str, float],
        top_k: int,
        extra_feature_arrays: dict[str, np.ndarray] | None = None,
    ) -> list[SearchResult]:
        scores = self.combined_scores(weights)
        return self.results_from_scores(
            query_index,
            scores,
            top_k,
            extra_feature_arrays=extra_feature_arrays,
        )

    def results_from_scores(
        self,
        query_index: int,
        score_matrix: np.ndarray,
        top_k: int,
        extra_feature_arrays: dict[str, np.ndarray] | None = None,
    ) -> list[SearchResult]:
        scores = score_matrix[query_index]
        order = np.argsort(-scores, kind="stable")[:top_k]
        all_features = dict(self.feature_arrays)
        if extra_feature_arrays:
            all_features.update(extra_feature_arrays)
        results: list[SearchResult] = []
        for rank, article_index in enumerate(order, start=1):
            feature_values = {
                name: _python_number(values[query_index, article_index])
                for name, values in all_features.items()
            }
            results.append(
                SearchResult(
                    article_id=self.article_ids[int(article_index)],
                    score=float(scores[article_index]),
                    rank=rank,
                    best_chunk_ids=list(
                        self.best_chunk_ids[query_index][int(article_index)]
                    ),
                    feature_values=feature_values,
                )
            )
        return results


class CharTfidfRetriever:
    """Sparse character TF-IDF retriever with article-level chunk aggregation."""

    INDEX_NAMES = ("title", "fulltext", "chunk", "chunk_context")

    def __init__(
        self,
        config: CharTfidfConfig | None = None,
        normalization_config: CharNormalizationConfig | None = None,
        aggregation_config: CharAggregationConfig | None = None,
    ) -> None:
        self.config = config or CharTfidfConfig()
        self.normalization_config = (
            normalization_config or CharNormalizationConfig()
        )
        self.aggregation_config = (
            aggregation_config or CharAggregationConfig()
        )
        self.normalizer = CharTextNormalizer(self.normalization_config)
        self.vectorizers: dict[str, TfidfVectorizer] = {}
        self.matrices: dict[str, sparse.csr_matrix] = {}
        self.article_ids: list[str] = []
        self.chunk_ids: list[str] = []
        self.chunk_article_indices = np.empty(0, dtype=np.int32)
        self.article_chunk_indices: list[np.ndarray] = []

    def fit(
        self,
        articles: Iterable[dict[str, Any]],
        chunks: Iterable[dict[str, Any]],
    ) -> None:
        article_rows = sorted(
            list(articles),
            key=lambda row: _sortable_id(str(row["article_id"])),
        )
        chunk_rows = sorted(list(chunks), key=lambda row: str(row["chunk_id"]))
        self.article_ids = [str(row["article_id"]) for row in article_rows]
        article_index = {
            article_id: index
            for index, article_id in enumerate(self.article_ids)
        }
        self.chunk_ids = [str(row["chunk_id"]) for row in chunk_rows]
        self.chunk_article_indices = np.asarray(
            [
                article_index[str(row["article_id"])]
                for row in chunk_rows
            ],
            dtype=np.int32,
        )
        self.article_chunk_indices = [
            np.flatnonzero(self.chunk_article_indices == index).astype(np.int32)
            for index in range(len(self.article_ids))
        ]

        documents = {
            "title": [str(row.get("title", "")) for row in article_rows],
            "fulltext": [
                str(row.get("clean_text", "")) for row in article_rows
            ],
            "chunk": [str(row.get("text", "")) for row in chunk_rows],
            "chunk_context": [
                str(row.get("text_with_context", "")) for row in chunk_rows
            ],
        }
        self.vectorizers = {}
        self.matrices = {}
        for name in self.INDEX_NAMES:
            vectorizer = self._new_vectorizer()
            matrix = vectorizer.fit_transform(documents[name]).astype(
                np.float32
            )
            self.vectorizers[name] = vectorizer
            self.matrices[name] = sparse.csr_matrix(matrix)

    def search(self, query: str, top_k: int) -> list[SearchResult]:
        batch = self.batch_extract_features([query], batch_size=1)
        return batch.rank_results(
            query_index=0,
            weights=self.aggregation_config.resolved_weights(),
            top_k=top_k,
        )

    def batch_search(
        self,
        queries: Sequence[str],
        top_k: int,
        batch_size: int = 64,
    ) -> list[list[SearchResult]]:
        features = self.batch_extract_features(queries, batch_size=batch_size)
        return [
            features.rank_results(
                query_index=index,
                weights=self.aggregation_config.resolved_weights(),
                top_k=top_k,
            )
            for index in range(features.query_count)
        ]

    def batch_extract_features(
        self,
        queries: Sequence[str],
        batch_size: int = 64,
    ) -> BatchCharFeatures:
        query_texts = [str(query) for query in queries]
        query_count = len(query_texts)
        article_count = len(self.article_ids)
        arrays = {
            name: np.zeros(
                (query_count, article_count),
                dtype=(
                    np.int32
                    if name.endswith("count_above_threshold")
                    else np.float32
                ),
            )
            for name in (
                "char_title_score",
                "char_fulltext_score",
                "char_chunk_max",
                "char_chunk_second",
                "char_chunk_mean_top3",
                "char_chunk_count_above_threshold",
                "char_chunk_context_max",
                "char_chunk_context_second",
                "char_chunk_context_mean_top3",
            )
        }
        best_chunk_ids: list[list[list[str]]] = [
            [[] for _ in range(article_count)]
            for _ in range(query_count)
        ]

        for start in range(0, query_count, batch_size):
            end = min(query_count, start + batch_size)
            query_batch = query_texts[start:end]
            title_scores = self._batch_similarity("title", query_batch)
            fulltext_scores = self._batch_similarity("fulltext", query_batch)
            chunk_scores = self._batch_similarity("chunk", query_batch)
            context_scores = self._batch_similarity(
                "chunk_context",
                query_batch,
            )
            arrays["char_title_score"][start:end] = title_scores
            arrays["char_fulltext_score"][start:end] = fulltext_scores

            for local_query_index in range(end - start):
                global_query_index = start + local_query_index
                self._aggregate_chunk_row(
                    chunk_scores[local_query_index],
                    arrays,
                    global_query_index,
                    prefix="char_chunk",
                    best_chunk_ids=best_chunk_ids[global_query_index],
                )
                self._aggregate_chunk_row(
                    context_scores[local_query_index],
                    arrays,
                    global_query_index,
                    prefix="char_chunk_context",
                    best_chunk_ids=None,
                )

        arrays["char_title_rank"] = _rank_rows(arrays["char_title_score"])
        arrays["char_fulltext_rank"] = _rank_rows(
            arrays["char_fulltext_score"]
        )
        arrays["char_chunk_rank"] = _rank_rows(arrays["char_chunk_max"])
        arrays["char_chunk_context_rank"] = _rank_rows(
            arrays["char_chunk_context_max"]
        )
        return BatchCharFeatures(
            article_ids=list(self.article_ids),
            query_texts=query_texts,
            feature_arrays=arrays,
            best_chunk_ids=best_chunk_ids,
        )

    def save(self, output_dir: str | Path) -> None:
        target = Path(output_dir)
        vectorizer_dir = target / "vectorizers" / self.config.name
        matrix_dir = target / "matrices" / self.config.name
        vectorizer_dir.mkdir(parents=True, exist_ok=True)
        matrix_dir.mkdir(parents=True, exist_ok=True)
        for name in self.INDEX_NAMES:
            joblib.dump(
                self.vectorizers[name],
                vectorizer_dir / f"{name}.joblib",
                compress=3,
                protocol=4,
            )
            sparse.save_npz(
                matrix_dir / f"{name}.npz",
                self.matrices[name],
                compressed=True,
            )
        np.save(
            matrix_dir / "chunk_article_indices.npy",
            self.chunk_article_indices,
            allow_pickle=False,
        )
        metadata = {
            "config": asdict(self.config),
            "normalization": asdict(self.normalization_config),
            "aggregation": {
                "chunk_score_threshold": (
                    self.aggregation_config.chunk_score_threshold
                ),
                "best_chunk_count": self.aggregation_config.best_chunk_count,
                "weights": self.aggregation_config.resolved_weights(),
            },
            "article_ids": self.article_ids,
            "chunk_ids": self.chunk_ids,
            "indexes": {
                name: {
                    "shape": list(self.matrices[name].shape),
                    "nnz": int(self.matrices[name].nnz),
                    "vocabulary_size": len(
                        self.vectorizers[name].vocabulary_
                    ),
                }
                for name in self.INDEX_NAMES
            },
        }
        _write_json(target / "vectorizers" / f"{self.config.name}.json", metadata)

    @classmethod
    def load(
        cls,
        output_dir: str | Path,
        variant_name: str,
    ) -> "CharTfidfRetriever":
        root = Path(output_dir)
        metadata = json.loads(
            (root / "vectorizers" / f"{variant_name}.json").read_text(
                encoding="utf-8"
            )
        )
        retriever = cls(
            config=CharTfidfConfig.from_dict(metadata["config"]),
            normalization_config=CharNormalizationConfig(
                **metadata["normalization"]
            ),
            aggregation_config=CharAggregationConfig(
                chunk_score_threshold=float(
                    metadata["aggregation"]["chunk_score_threshold"]
                ),
                best_chunk_count=int(
                    metadata["aggregation"]["best_chunk_count"]
                ),
                weights={
                    str(name): float(weight)
                    for name, weight in metadata["aggregation"]["weights"].items()
                },
            ),
        )
        retriever.article_ids = [
            str(value) for value in metadata["article_ids"]
        ]
        retriever.chunk_ids = [str(value) for value in metadata["chunk_ids"]]
        vectorizer_dir = root / "vectorizers" / variant_name
        matrix_dir = root / "matrices" / variant_name
        retriever.vectorizers = {
            name: joblib.load(vectorizer_dir / f"{name}.joblib")
            for name in cls.INDEX_NAMES
        }
        retriever.matrices = {
            name: sparse.load_npz(matrix_dir / f"{name}.npz").tocsr()
            for name in cls.INDEX_NAMES
        }
        retriever.chunk_article_indices = np.load(
            matrix_dir / "chunk_article_indices.npy",
            allow_pickle=False,
        )
        retriever.article_chunk_indices = [
            np.flatnonzero(retriever.chunk_article_indices == index).astype(
                np.int32
            )
            for index in range(len(retriever.article_ids))
        ]
        return retriever

    def _new_vectorizer(self) -> TfidfVectorizer:
        return TfidfVectorizer(
            analyzer=self.config.analyzer,
            ngram_range=self.config.ngram_range,
            lowercase=False,
            preprocessor=self.normalizer,
            sublinear_tf=self.config.sublinear_tf,
            min_df=self.config.min_df,
            max_features=self.config.max_features,
            norm="l2",
            dtype=np.float32,
        )

    def _batch_similarity(
        self,
        index_name: str,
        queries: Sequence[str],
    ) -> np.ndarray:
        query_matrix = self.vectorizers[index_name].transform(queries).astype(
            np.float32
        )
        similarities = query_matrix @ self.matrices[index_name].T
        return similarities.toarray().astype(np.float32, copy=False)

    def _aggregate_chunk_row(
        self,
        chunk_scores: np.ndarray,
        arrays: dict[str, np.ndarray],
        query_index: int,
        prefix: str,
        best_chunk_ids: list[list[str]] | None,
    ) -> None:
        for article_index, indices in enumerate(self.article_chunk_indices):
            if indices.size == 0:
                continue
            scores = chunk_scores[indices]
            local_order = np.argsort(-scores, kind="stable")
            top_local = local_order[:3]
            top_scores = scores[top_local]
            arrays[f"{prefix}_max"][query_index, article_index] = top_scores[0]
            if top_scores.size > 1:
                arrays[f"{prefix}_second"][
                    query_index,
                    article_index,
                ] = top_scores[1]
            arrays[f"{prefix}_mean_top3"][
                query_index,
                article_index,
            ] = float(np.mean(top_scores))
            count_name = f"{prefix}_count_above_threshold"
            if count_name in arrays:
                arrays[count_name][query_index, article_index] = np.count_nonzero(
                    scores >= self.aggregation_config.chunk_score_threshold
                )
            if best_chunk_ids is not None:
                best_chunk_ids[article_index] = [
                    self.chunk_ids[int(indices[local_index])]
                    for local_index in local_order[
                        : self.aggregation_config.best_chunk_count
                    ]
                ]


def _rank_rows(scores: np.ndarray) -> np.ndarray:
    ranks = np.empty(scores.shape, dtype=np.int32)
    for query_index in range(scores.shape[0]):
        order = np.argsort(-scores[query_index], kind="stable")
        ranks[query_index, order] = np.arange(
            1,
            scores.shape[1] + 1,
            dtype=np.int32,
        )
    return ranks


def _python_number(value: np.generic | float | int) -> float | int:
    if isinstance(value, np.integer):
        return int(value)
    return float(value)


def _sortable_id(value: str) -> tuple[int, int | str]:
    return (0, int(value)) if value.isdigit() else (1, value)


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")
    temporary.replace(path)

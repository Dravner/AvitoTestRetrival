from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from src.retrieval.char_tfidf import CharTextNormalizer


WORD_TOKEN_PATTERN = re.compile(
    r"<[A-Z][A-Z0-9_:-]*>|[0-9A-Za-zА-Яа-яЁё_]+"
    r"(?:-[0-9A-Za-zА-Яа-яЁё_]+)*"
)


def word_tokenize(value: str) -> list[str]:
    return WORD_TOKEN_PATTERN.findall(value)


@dataclass(frozen=True, slots=True)
class VectorizerConfig:
    analyzer: str
    ngram_range: tuple[int, int]
    min_df: int
    max_features: int | None
    sublinear_tf: bool


def build_query_vectorizer(
    config: VectorizerConfig,
) -> TfidfVectorizer:
    normalizer = CharTextNormalizer()
    if config.analyzer in {"char", "char_wb"}:
        return TfidfVectorizer(
            analyzer=config.analyzer,
            ngram_range=config.ngram_range,
            min_df=config.min_df,
            max_features=config.max_features,
            sublinear_tf=config.sublinear_tf,
            lowercase=False,
            preprocessor=normalizer,
            norm="l2",
            dtype=np.float32,
        )
    return TfidfVectorizer(
        analyzer="word",
        ngram_range=config.ngram_range,
        min_df=config.min_df,
        max_features=config.max_features,
        sublinear_tf=config.sublinear_tf,
        lowercase=False,
        preprocessor=normalizer,
        tokenizer=word_tokenize,
        token_pattern=None,
        norm="l2",
        dtype=np.float32,
    )


def fit_transform_queries(
    train_texts: Sequence[str],
    validation_texts: Sequence[str],
    config: VectorizerConfig,
) -> tuple[TfidfVectorizer, object, object]:
    vectorizer = build_query_vectorizer(config)
    train_matrix = vectorizer.fit_transform(train_texts).astype(np.float32)
    validation_matrix = vectorizer.transform(validation_texts).astype(
        np.float32
    )
    return vectorizer, train_matrix, validation_matrix

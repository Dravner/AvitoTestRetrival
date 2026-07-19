import math

import pytest

from src.retrieval.article_score_aggregation import AggregationConfig
from src.retrieval.bm25_plus import BM25Config, BM25PlusIndex, BM25PlusRetriever
from src.retrieval.lexical_tokenizer import LexicalTokenizer, TokenizerConfig


def test_bm25_plus_formula_on_tiny_corpus() -> None:
    config = BM25Config(
        k1=1.2,
        b=0.75,
        delta=1.0,
        idf_mode="lucene",
    )
    index = BM25PlusIndex(config)
    index.fit(
        [
            ("d1", ["товар", "товар", "доставка"]),
            ("d2", ["доставка"]),
        ]
    )

    result = index.search(["товар"], top_k=2, use_bm25_plus=True)
    document_count = 2
    document_frequency = 1
    idf = math.log(
        1
        + (document_count - document_frequency + 0.5)
        / (document_frequency + 0.5)
    )
    average_length = 2
    length_norm = 1 - 0.75 + 0.75 * 3 / average_length
    saturated_tf = 2 * (1.2 + 1) / (2 + 1.2 * length_norm)
    expected = idf * (saturated_tf + 1.0)

    assert result[0].doc_id == "d1"
    assert result[0].score == pytest.approx(expected)
    assert len(result) == 1


def test_bm25_is_bm25_plus_with_zero_delta() -> None:
    index = BM25PlusIndex(BM25Config(delta=2.0))
    index.fit([("d1", ["а", "б"]), ("d2", ["а"])])

    bm25 = index.search(["а"], use_bm25_plus=False)
    bm25_plus = index.search(["а"], use_bm25_plus=True)

    assert bm25_plus[0].score > bm25[0].score
    overridden = index.search(
        ["а"],
        use_bm25_plus=True,
        delta_override=0.0,
    )
    assert overridden[0].score == pytest.approx(bm25[0].score)


def test_retriever_returns_article_features_and_best_chunks() -> None:
    retriever = BM25PlusRetriever(
        LexicalTokenizer(TokenizerConfig()),
        BM25Config(),
        AggregationConfig(
            chunk_score_threshold=0.1,
            best_chunk_count=2,
            weights={
                "bm25_title_score": 1.0,
                "bm25_chunk_max": 1.0,
            },
        ),
    )
    retriever.fit(
        [
            {
                "article_id": "1",
                "title": "Авито доставка",
                "clean_text": "Как отправить товар.",
            },
            {
                "article_id": "2",
                "title": "Профиль",
                "clean_text": "Как изменить имя.",
            },
        ],
        [
            {
                "article_id": "1",
                "chunk_id": "1_0000",
                "text": "Отнесите товар в пункт выдачи.",
                "text_with_context": "Авито доставка Отнесите товар в пункт выдачи.",
            },
            {
                "article_id": "2",
                "chunk_id": "2_0000",
                "text": "Измените имя в настройках.",
                "text_with_context": "Профиль Измените имя в настройках.",
            },
        ],
    )

    results = retriever.search("как отправить товар доставкой", top_k=2)

    assert results[0].article_id == "1"
    assert results[0].rank == 1
    assert results[0].best_chunk_ids == ["1_0000"]
    assert "bm25_title_score" in results[0].feature_values
    assert "bm25_chunk_second" in results[0].feature_values
    assert "title_rank" in results[0].feature_values

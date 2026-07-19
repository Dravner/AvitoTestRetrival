import numpy as np

from src.retrieval.char_tfidf import (
    CharAggregationConfig,
    CharNormalizationConfig,
    CharTfidfConfig,
    CharTfidfRetriever,
)


def make_retriever() -> CharTfidfRetriever:
    retriever = CharTfidfRetriever(
        CharTfidfConfig(
            name="test",
            analyzer="char_wb",
            ngram_range=(2, 5),
            min_df=1,
            max_features=None,
        ),
        CharNormalizationConfig(),
        CharAggregationConfig(
            chunk_score_threshold=0.05,
            best_chunk_count=2,
            weights={"char_chunk_max": 1.0},
        ),
    )
    articles = [
        {
            "article_id": "1",
            "title": "Авито Доставка и возврат денег",
            "clean_text": (
                "Как отправить товар через Авито Доставку. "
                "Когда вернутся деньги за возврат. Служба СДЭК."
            ),
        },
        {
            "article_id": "2",
            "title": "Настройки профиля",
            "clean_text": "Как изменить имя и номер телефона в профиле.",
        },
        {
            "article_id": "3",
            "title": "Яндекс Доставка",
            "clean_text": "Отправка через службу Яндекс Доставка.",
        },
    ]
    chunks = [
        {
            "article_id": "1",
            "chunk_id": "1_0000",
            "text": "Авито Доставка: отправьте товар через СДЭК.",
            "text_with_context": (
                "Авито Доставка > Отправка "
                "Авито Доставка: отправьте товар через СДЭК."
            ),
        },
        {
            "article_id": "1",
            "chunk_id": "1_0001",
            "text": "Деньги вернутся после возврата до <DATE>.",
            "text_with_context": (
                "Авито Доставка > Возврат "
                "Деньги вернутся после возврата до <DATE>."
            ),
        },
        {
            "article_id": "2",
            "chunk_id": "2_0000",
            "text": "Откройте настройки профиля.",
            "text_with_context": "Профиль > Настройки Откройте настройки профиля.",
        },
        {
            "article_id": "3",
            "chunk_id": "3_0000",
            "text": "Яндекс Доставка принимает посылки.",
            "text_with_context": (
                "Яндекс Доставка > Отправка "
                "Яндекс Доставка принимает посылки."
            ),
        },
    ]
    retriever.fit(articles, chunks)
    return retriever


def test_required_spelling_variants_rank_the_same_article_first() -> None:
    retriever = make_retriever()
    queries = [
        "авито доставка",
        "авитодоставка",
        "вернут деньги",
        "вернутся деньги",
        "авито даставка",
        "авито   доставка",
        "возврат до <DATE>",
        "сдэк доставка",
        "СДЭК-доставка",
    ]

    results = retriever.batch_search(queries, top_k=3, batch_size=3)

    assert all(result[0].article_id == "1" for result in results)


def test_batch_features_have_expected_shape_and_ranks() -> None:
    retriever = make_retriever()
    features = retriever.batch_extract_features(
        ["авитодоставка", "настройки профиля"],
        batch_size=2,
    )

    assert features.feature_arrays["char_title_score"].shape == (2, 3)
    assert features.feature_arrays["char_chunk_max"].shape == (2, 3)
    assert features.feature_arrays["char_title_rank"].dtype == np.int32
    assert (
        features.feature_arrays["char_chunk_count_above_threshold"].dtype
        == np.int32
    )
    assert features.best_chunk_ids[0][0]
    assert features.feature_arrays["char_chunk_rank"][0, 0] == 1


def test_saved_artifacts_can_be_loaded_without_fit(tmp_path) -> None:
    retriever = make_retriever()
    retriever.save(tmp_path)
    loaded = CharTfidfRetriever.load(tmp_path, "test")

    result = loaded.search("авитодоставка", top_k=1)

    assert result[0].article_id == "1"
    assert "char_chunk_second" in result[0].feature_values


def test_placeholder_is_preserved_by_normalizer() -> None:
    retriever = make_retriever()

    assert "<DATE>" in retriever.normalizer("Возврат до <DATE>.")

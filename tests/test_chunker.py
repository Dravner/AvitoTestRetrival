from src.data.models import ProcessedArticle, StructuralBlock
from src.preprocessing.chunker import Chunker, ChunkingConfig
from src.preprocessing.html_parser import HtmlArticleParser


def make_chunker() -> Chunker:
    return Chunker(
        ChunkingConfig(
            min_tokens=30,
            target_tokens=40,
            max_tokens=55,
            overlap_min_tokens=8,
            overlap_target_tokens=10,
            overlap_max_tokens=12,
            min_chunk_tokens=3,
        )
    )


def test_very_long_paragraph_is_split_without_truncation() -> None:
    words = [f"слово{i}" for i in range(180)]
    article = HtmlArticleParser().parse("4219", "Длинная статья", f"<p>{' '.join(words)}.</p>")
    chunks = make_chunker().chunk_article(article)
    combined = " ".join(chunk.text for chunk in chunks)

    assert len(chunks) > 1
    assert all(chunk.token_count <= 55 for chunk in chunks)
    assert all(word in combined for word in words)
    assert chunks[0].chunk_id == "4219_0000"
    assert chunks[-1].block_ids == [0]


def test_very_short_article_still_has_one_chunk() -> None:
    article = HtmlArticleParser().parse("8", "Короткая", "<p>Готово.</p>")
    chunks = make_chunker().chunk_article(article)

    assert len(chunks) == 1
    assert chunks[0].text == "Готово."
    assert "Заголовок: Короткая" in chunks[0].text_with_context


def test_chunks_keep_title_breadcrumb_and_block_ids() -> None:
    article = ProcessedArticle(
        article_id="9",
        title="Оплата",
        raw_html="",
        clean_text="",
        title_and_text="",
        outgoing_article_ids=[],
        blocks=[
            StructuralBlock(4, "heading", ["Возврат"], "Возврат"),
            StructuralBlock(
                5,
                "paragraph",
                ["Возврат"],
                "Первое предложение о возврате. Второе предложение с подробностями.",
            ),
            StructuralBlock(
                6,
                "paragraph",
                ["Возврат"],
                "Третье предложение объясняет сроки. Четвёртое завершает инструкцию.",
            ),
        ],
    )
    chunks = make_chunker().chunk_article(article)

    assert chunks
    assert all(chunk.title == "Оплата" for chunk in chunks)
    assert all(chunk.breadcrumb == ["Возврат"] for chunk in chunks)
    assert all("Заголовок: Оплата" in chunk.text_with_context for chunk in chunks)
    assert all("Раздел: Возврат" in chunk.text_with_context for chunk in chunks)
    assert set(chunks[0].block_ids).issubset({4, 5, 6})


def test_empty_article_gets_non_empty_fallback_chunk() -> None:
    article = HtmlArticleParser().parse("10", "", "<div></div>")
    chunks = make_chunker().chunk_article(article)

    assert len(chunks) == 1
    assert chunks[0].text
    assert chunks[0].token_count > 0


def test_short_tail_is_rebalanced_when_pair_has_enough_text() -> None:
    paragraphs = "".join(
        f"<p>Предложение {index} содержит достаточно слов для проверки балансировки хвоста.</p>"
        for index in range(18)
    )
    article = HtmlArticleParser().parse("11", "Балансировка", paragraphs)
    chunks = make_chunker().chunk_article(article)

    assert len(chunks) > 1
    assert chunks[-1].token_count >= 30
    assert all(chunk.token_count <= 55 for chunk in chunks)

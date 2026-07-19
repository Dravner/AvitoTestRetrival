from src.preprocessing.html_parser import HtmlArticleParser


def test_parses_regular_article_and_removes_technical_markup() -> None:
    html = """
    <style>.hidden { display: none; }</style>
    <script>alert("no")</script>
    <h2>Оплата</h2>
    <p>Первый   абзац.</p>
    <p>Второй абзац.</p>
    <div style="display: none">Технический текст</div>
    """
    article = HtmlArticleParser().parse("1", " Заголовок ", html)

    assert article.title == "Заголовок"
    assert "Первый абзац." in article.clean_text
    assert "Второй абзац." in article.clean_text
    assert "Первый   абзац" not in article.clean_text
    assert "alert" not in article.clean_text
    assert "Технический" not in article.clean_text
    assert [block.block_type for block in article.blocks] == [
        "heading",
        "paragraph",
        "paragraph",
    ]


def test_extracts_table_rows_without_losing_cells() -> None:
    html = """
    <table>
      <tr><th>Тариф</th><th>Цена</th></tr>
      <tr><td>Базовый</td><td>100 ₽</td></tr>
    </table>
    """
    article = HtmlArticleParser().parse("2", "Тарифы", html)
    rows = [block.text for block in article.blocks if block.block_type == "table_row"]

    assert rows == ["Тариф | Цена", "Базовый | 100 ₽"]
    assert "Базовый" in article.clean_text


def test_extracts_tabs_spoilers_and_breadcrumbs() -> None:
    html = """
    <div class="tabset">
      <label class="tab-label">На сайте</label>
      <label class="tab-label">В приложении</label>
      <div class="tab-panels">
        <div class="tab-panel"><p>Откройте настройки сайта.</p></div>
        <div class="tab-panel">
          <div class="spoiler">
            <div class="spoiler-text"><p>Показать шаги</p></div>
            <div class="spoiler-content"><p>Нажмите кнопку.</p></div>
          </div>
        </div>
      </div>
    </div>
    """
    article = HtmlArticleParser().parse("3", "Инструкция", html)

    assert article.ui_labels == ["На сайте", "В приложении", "Показать шаги"]
    button_block = next(block for block in article.blocks if block.text == "Нажмите кнопку.")
    assert button_block.breadcrumb == ["В приложении", "Показать шаги"]
    assert any(block.block_type == "tab_label" for block in article.blocks)
    assert any(block.block_type == "spoiler_title" for block in article.blocks)


def test_extracts_internal_article_links_and_anchor_text() -> None:
    html = """
    <p>
      <a href="https://support.avito.ru/articles/4219?x=1">Первая статья</a>
      <a href="/pro/articles/4220#part">Вторая статья</a>
      <a href="https://support.avito.ru/sections/12?articleId=4230">Третья статья</a>
      <a href="https://example.com/articles/9999">Внешняя ссылка</a>
    </p>
    """
    article = HtmlArticleParser().parse("10", "Ссылки", html)

    assert article.outgoing_article_ids == ["4219", "4220", "4230"]
    assert "Первая статья Вторая статья" in article.clean_text
    assert "статья ." not in article.clean_text
    assert [link.text for link in article.links] == [
        "Первая статья",
        "Вторая статья",
        "Третья статья",
        "Внешняя ссылка",
    ]


def test_preserves_placeholders() -> None:
    html = "<p>Цена: <MONEY>, дата: <DATE>, заказ: <ID>, код: <CUSTOM_42>.</p>"
    article = HtmlArticleParser().parse("4", "Шаблоны", html)

    for placeholder in ("<MONEY>", "<DATE>", "<ID>", "<CUSTOM_42>"):
        assert placeholder in article.clean_text


def test_repeated_headings_are_not_deduplicated() -> None:
    html = "<h2>Шаги</h2><p>Один.</p><h2>Шаги</h2><p>Два.</p>"
    article = HtmlArticleParser().parse("5", "Повторы", html)

    assert article.section_headings == ["Шаги", "Шаги"]
    assert sum(block.block_type == "heading" for block in article.blocks) == 2


def test_empty_damaged_html_and_missing_title_do_not_crash() -> None:
    parser = HtmlArticleParser()
    damaged = parser.parse("6", None, "<div><p>Незакрытый блок<script>bad()")
    empty = parser.parse("7", "", "<p></p><div>")

    assert damaged.title == ""
    assert damaged.clean_text == "Незакрытый блок"
    assert empty.title == ""
    assert empty.clean_text == ""
    assert empty.blocks == []

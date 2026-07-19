from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Iterable
from urllib.parse import parse_qs, urlparse

from bs4 import BeautifulSoup, NavigableString, Tag

from src.data.models import ArticleLink, ProcessedArticle, StructuralBlock

LOGGER = logging.getLogger(__name__)

PLACEHOLDER_RE = re.compile(r"<([A-Z][A-Z0-9_:-]*)>")
WHITESPACE_RE = re.compile(r"[ \t\r\f\v]+")
BLANK_LINES_RE = re.compile(r"\n{3,}")
SPACE_BEFORE_PUNCTUATION_RE = re.compile(r"\s+([,.;:!?…%)\]»])")
SPACE_AFTER_OPENING_RE = re.compile(r"([(\[«])\s+")
ARTICLE_PATH_RE = re.compile(r"/(?:[^/?#]+/)?articles/(\d+)(?:[/?#]|$)")
TECHNICAL_TAGS = {
    "script",
    "style",
    "noscript",
    "template",
    "svg",
    "canvas",
    "iframe",
    "object",
}
TECHNICAL_CLASSES = {
    "visually-hidden",
    "sr-only",
    "technical",
    "technical-element",
}
HEADING_LEVELS = {"h1": 1, "h2": 2, "h3": 3, "h4": 4, "h5": 5, "h6": 6}


@dataclass(frozen=True, slots=True)
class HtmlParserConfig:
    parser: str = "lxml"
    preserve_image_alt: bool = True


class HtmlArticleParser:
    """Convert help-center HTML into clean text and semantic blocks."""

    def __init__(self, config: HtmlParserConfig | None = None) -> None:
        self.config = config or HtmlParserConfig()
        self._placeholders: dict[str, str] = {}
        self._blocks: list[StructuralBlock] = []
        self._section_headings: list[str] = []
        self._ui_labels: list[str] = []

    def parse(self, article_id: str | int, title: str | None, raw_html: str | None) -> ProcessedArticle:
        article_id_str = str(article_id)
        normalized_title = self._normalize_text(title or "")
        original_html = raw_html or ""

        self._placeholders = {}
        self._blocks = []
        self._section_headings = []
        self._ui_labels = []

        protected_html = self._protect_placeholders(original_html)
        try:
            soup = BeautifulSoup(protected_html, self.config.parser)
        except Exception:
            LOGGER.exception(
                "Failed to parse article %s with %s; falling back to html.parser",
                article_id_str,
                self.config.parser,
            )
            soup = BeautifulSoup(protected_html, "html.parser")

        self._remove_technical_elements(soup)
        links = self._extract_links(soup)

        root = soup.body or soup
        self._walk_children(root, breadcrumb=[], heading_stack=[])

        clean_text = "\n".join(block.text for block in self._blocks if block.text)
        clean_text = self._normalize_multiline_text(clean_text)
        title_and_text = self._normalize_multiline_text(
            "\n".join(part for part in (normalized_title, clean_text) if part)
        )
        outgoing_ids = sorted(
            {
                link.target_article_id
                for link in links
                if link.target_article_id is not None and link.target_article_id != article_id_str
            },
            key=lambda value: int(value) if value.isdigit() else value,
        )

        return ProcessedArticle(
            article_id=article_id_str,
            title=normalized_title,
            raw_html=original_html,
            clean_text=clean_text,
            title_and_text=title_and_text,
            outgoing_article_ids=outgoing_ids,
            links=links,
            section_headings=list(self._section_headings),
            ui_labels=list(self._ui_labels),
            blocks=list(self._blocks),
        )

    def _protect_placeholders(self, html: str) -> str:
        def replace(match: re.Match[str]) -> str:
            sentinel = f"__HTML_PLACEHOLDER_{len(self._placeholders):06d}__"
            self._placeholders[sentinel] = match.group(0)
            return sentinel

        return PLACEHOLDER_RE.sub(replace, html)

    def _restore_placeholders(self, text: str) -> str:
        for sentinel, placeholder in self._placeholders.items():
            text = text.replace(sentinel, placeholder)
        return text

    def _normalize_text(self, text: str) -> str:
        restored = self._restore_placeholders(str(text))
        restored = restored.replace("\xa0", " ").replace("\u200b", "")
        restored = restored.replace("\u200e", "").replace("\u200f", "")
        lines = [WHITESPACE_RE.sub(" ", line).strip() for line in restored.splitlines()]
        normalized = "\n".join(line for line in lines if line).strip()
        normalized = SPACE_BEFORE_PUNCTUATION_RE.sub(r"\1", normalized)
        return SPACE_AFTER_OPENING_RE.sub(r"\1", normalized)

    def _normalize_multiline_text(self, text: str) -> str:
        normalized = self._normalize_text(text)
        return BLANK_LINES_RE.sub("\n\n", normalized).strip()

    def _remove_technical_elements(self, soup: BeautifulSoup) -> None:
        for element in list(soup.find_all(TECHNICAL_TAGS)):
            element.decompose()

        for element in list(soup.find_all(True)):
            if element.attrs is None:
                continue
            classes = {str(value).lower() for value in element.get("class", [])}
            style = str(element.get("style", "")).replace(" ", "").lower()
            aria_hidden = str(element.get("aria-hidden", "")).lower()
            is_hidden = (
                element.has_attr("hidden")
                or aria_hidden == "true"
                or "display:none" in style
                or "visibility:hidden" in style
                or bool(classes & TECHNICAL_CLASSES)
            )
            if is_hidden:
                element.decompose()

    def _extract_links(self, soup: BeautifulSoup) -> list[ArticleLink]:
        links: list[ArticleLink] = []
        for anchor in soup.find_all("a"):
            href = self._normalize_text(str(anchor.get("href", "")))
            text = self._element_text(anchor)
            if not href and not text:
                continue
            links.append(
                ArticleLink(
                    href=href,
                    text=text,
                    target_article_id=self._extract_article_id(href),
                )
            )
        return links

    @staticmethod
    def _extract_article_id(href: str) -> str | None:
        if not href:
            return None
        parsed = urlparse(href)
        host = parsed.netloc.lower()
        if host and host not in {"support.avito.ru", "www.support.avito.ru"}:
            return None

        path_match = ARTICLE_PATH_RE.search(parsed.path)
        if path_match:
            return path_match.group(1)

        query = parse_qs(parsed.query)
        for key, values in query.items():
            if key.lower() == "articleid" and values:
                value = values[0]
                if value.isdigit():
                    return value
        return None

    def _walk_children(
        self,
        parent: Tag | BeautifulSoup,
        breadcrumb: list[str],
        heading_stack: list[str],
    ) -> None:
        for child in list(parent.children):
            if isinstance(child, NavigableString):
                text = self._normalize_text(str(child))
                if text:
                    self._add_block("text", breadcrumb or heading_stack, text)
                continue
            if not isinstance(child, Tag) or child.attrs is None:
                continue
            self._walk_element(child, breadcrumb, heading_stack)

    def _walk_element(
        self,
        element: Tag,
        breadcrumb: list[str],
        heading_stack: list[str],
    ) -> None:
        name = element.name.lower()
        classes = {str(value).lower() for value in element.get("class", [])}

        if name in HEADING_LEVELS:
            text = self._element_text(element)
            if not text:
                return
            level = HEADING_LEVELS[name]
            del heading_stack[level - 1 :]
            while len(heading_stack) < level - 1:
                heading_stack.append("")
            if len(heading_stack) == level - 1:
                heading_stack.append(text)
            else:
                heading_stack[level - 1] = text
            active = [part for part in heading_stack if part]
            self._section_headings.append(text)
            self._add_block("heading", breadcrumb + active, text)
            return

        if name in {"p", "blockquote", "pre"}:
            text = self._element_text(element)
            self._add_block(name if name != "p" else "paragraph", breadcrumb or heading_stack, text)
            return

        if name in {"ul", "ol"}:
            self._walk_list(element, breadcrumb or heading_stack, heading_stack)
            return

        if name == "table":
            self._walk_table(element, breadcrumb or heading_stack)
            return

        if name == "div" and "tabset" in classes:
            self._walk_tabset(element, breadcrumb, heading_stack)
            return

        if name == "div" and "spoiler" in classes:
            self._walk_spoiler(element, breadcrumb, heading_stack)
            return

        if name == "label":
            text = self._element_text(element)
            if text:
                self._ui_labels.append(text)
                self._add_block("ui_label", breadcrumb or heading_stack, text)
            return

        if name == "img":
            if self.config.preserve_image_alt:
                alt = self._normalize_text(str(element.get("alt", "")))
                self._add_block("image_alt", breadcrumb or heading_stack, alt)
            return

        if name == "input":
            return

        if name == "br":
            return

        if name == "chunk":
            chunk_title = self._normalize_text(str(element.get("title", "")))
            next_breadcrumb = list(breadcrumb)
            if chunk_title:
                self._ui_labels.append(chunk_title)
                self._add_block("chunk_title", breadcrumb or heading_stack, chunk_title)
                next_breadcrumb.append(chunk_title)
            self._walk_children(element, next_breadcrumb, list(heading_stack))
            return

        self._walk_children(element, breadcrumb, heading_stack)

    def _walk_tabset(
        self,
        tabset: Tag,
        breadcrumb: list[str],
        heading_stack: list[str],
    ) -> None:
        labels = [
            self._element_text(label)
            for label in tabset.find_all("label", class_="tab-label", recursive=False)
        ]
        labels = [label for label in labels if label]
        for label in labels:
            self._ui_labels.append(label)
            self._add_block("tab_label", breadcrumb or heading_stack, label)

        panels_container = tabset.find("div", class_="tab-panels", recursive=False)
        panels = (
            panels_container.find_all("div", class_="tab-panel", recursive=False)
            if panels_container is not None
            else []
        )
        for index, panel in enumerate(panels):
            panel_label = labels[index] if index < len(labels) else f"Вкладка {index + 1}"
            self._walk_children(
                panel,
                breadcrumb + [panel_label],
                list(heading_stack),
            )

        handled_ids = {id(panel) for panel in panels}
        for child in tabset.find_all(recursive=False):
            child_classes = {str(value).lower() for value in child.get("class", [])}
            if (
                child.name in {"input", "label"}
                or "tab-panels" in child_classes
                or id(child) in handled_ids
            ):
                continue
            self._walk_element(child, breadcrumb, heading_stack)

    def _walk_spoiler(
        self,
        spoiler: Tag,
        breadcrumb: list[str],
        heading_stack: list[str],
    ) -> None:
        title_container = spoiler.find("div", class_="spoiler-text")
        title = self._element_text(title_container) if title_container else ""
        if title:
            self._ui_labels.append(title)
            self._add_block("spoiler_title", breadcrumb or heading_stack, title)

        content = spoiler.find("div", class_="spoiler-content")
        if content is not None:
            self._walk_children(
                content,
                breadcrumb + ([title] if title else []),
                list(heading_stack),
            )

    def _walk_list(
        self,
        list_element: Tag,
        breadcrumb: list[str],
        heading_stack: list[str],
    ) -> None:
        list_type = "ordered_list_item" if list_element.name.lower() == "ol" else "unordered_list_item"
        for item in list_element.find_all("li", recursive=False):
            direct_parts: list[str] = []
            nested_elements: list[Tag] = []
            for child in item.children:
                if isinstance(child, NavigableString):
                    text = self._normalize_text(str(child))
                    if text:
                        direct_parts.append(text)
                elif isinstance(child, Tag):
                    child_name = child.name.lower()
                    child_classes = {str(value).lower() for value in child.get("class", [])}
                    if child_name in {"ul", "ol", "table"} or (
                        child_name == "div"
                        and ("spoiler" in child_classes or "tabset" in child_classes)
                    ):
                        nested_elements.append(child)
                    else:
                        text = self._element_text_excluding(
                            child,
                            excluded_names={"ul", "ol", "table"},
                            excluded_classes={"spoiler", "tabset"},
                        )
                        if text:
                            direct_parts.append(text)
                        for nested in child.find_all(["ul", "ol", "table", "div"]):
                            nested_classes = {
                                str(value).lower() for value in nested.get("class", [])
                            }
                            if nested.name in {"ul", "ol", "table"} or (
                                nested.name == "div"
                                and ("spoiler" in nested_classes or "tabset" in nested_classes)
                            ):
                                if not any(parent in nested_elements for parent in nested.parents):
                                    nested_elements.append(nested)

            self._add_block(list_type, breadcrumb, "\n".join(direct_parts))
            for nested in nested_elements:
                self._walk_element(nested, breadcrumb, list(heading_stack))

    def _walk_table(self, table: Tag, breadcrumb: list[str]) -> None:
        rows = [
            row
            for row in table.find_all("tr")
            if row.find_parent("table") is table
        ]
        for row in rows:
            cells: list[str] = []
            for cell in row.find_all(["th", "td"], recursive=False):
                text = self._element_text_excluding(cell, excluded_names={"table"})
                if text:
                    cells.append(text.replace("\n", " / "))
            self._add_block("table_row", breadcrumb, " | ".join(cells))

        for nested_table in table.find_all("table"):
            if nested_table.find_parent("table") is table:
                self._walk_table(nested_table, breadcrumb)

    def _element_text(self, element: Tag | None) -> str:
        if element is None:
            return ""
        return self._normalize_multiline_text(element.get_text(separator=" ", strip=True))

    def _element_text_excluding(
        self,
        element: Tag,
        excluded_names: set[str] | None = None,
        excluded_classes: set[str] | None = None,
    ) -> str:
        excluded_names = excluded_names or set()
        excluded_classes = excluded_classes or set()
        parts: list[str] = []

        def visit(node: Tag | NavigableString) -> None:
            if isinstance(node, NavigableString):
                text = self._normalize_text(str(node))
                if text:
                    parts.append(text)
                return
            if not isinstance(node, Tag):
                return
            classes = {str(value).lower() for value in node.get("class", [])}
            if node.name.lower() in excluded_names or classes & excluded_classes:
                return
            for child in node.children:
                visit(child)

        visit(element)
        return self._normalize_multiline_text(" ".join(parts))

    def _add_block(self, block_type: str, breadcrumb: Iterable[str], text: str) -> None:
        normalized = self._normalize_multiline_text(text)
        if not normalized:
            return
        clean_breadcrumb = [
            normalized_part
            for part in breadcrumb
            if (normalized_part := self._normalize_text(str(part)))
        ]
        self._blocks.append(
            StructuralBlock(
                block_id=len(self._blocks),
                block_type=block_type,
                breadcrumb=clean_breadcrumb,
                text=normalized,
            )
        )

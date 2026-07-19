from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class StructuralBlock:
    block_id: int
    block_type: str
    breadcrumb: list[str]
    text: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ArticleLink:
    href: str
    text: str
    target_article_id: str | None = None
    target_in_corpus: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ProcessedArticle:
    article_id: str
    title: str
    raw_html: str
    clean_text: str
    title_and_text: str
    outgoing_article_ids: list[str]
    links: list[ArticleLink] = field(default_factory=list)
    section_headings: list[str] = field(default_factory=list)
    ui_labels: list[str] = field(default_factory=list)
    blocks: list[StructuralBlock] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "article_id": self.article_id,
            "title": self.title,
            "raw_html": self.raw_html,
            "clean_text": self.clean_text,
            "title_and_text": self.title_and_text,
            "outgoing_article_ids": self.outgoing_article_ids,
            "links": [link.to_dict() for link in self.links],
            "section_headings": self.section_headings,
            "ui_labels": self.ui_labels,
            "blocks": [block.to_dict() for block in self.blocks],
        }


@dataclass(slots=True)
class ArticleChunk:
    article_id: str
    chunk_id: str
    title: str
    breadcrumb: list[str]
    text: str
    text_with_context: str
    token_count: int
    block_ids: list[int]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

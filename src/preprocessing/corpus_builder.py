from __future__ import annotations

import json
import logging
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.ipc as ipc
import yaml

from src.data.models import ArticleChunk, ArticleLink, ProcessedArticle
from src.preprocessing.chunker import Chunker, ChunkingConfig
from src.preprocessing.html_parser import HtmlArticleParser, HtmlParserConfig

LOGGER = logging.getLogger(__name__)
REQUIRED_COLUMNS = {"article_id", "title", "body"}


@dataclass(frozen=True, slots=True)
class PreprocessingConfig:
    html: HtmlParserConfig
    chunking: ChunkingConfig

    @classmethod
    def from_yaml(cls, path: str | Path) -> "PreprocessingConfig":
        with Path(path).open("r", encoding="utf-8") as stream:
            raw = yaml.safe_load(stream) or {}
        return cls(
            html=HtmlParserConfig(**(raw.get("html") or {})),
            chunking=ChunkingConfig(**(raw.get("chunking") or {})),
        )


@dataclass(frozen=True, slots=True)
class SourceArticle:
    article_id: str
    title: str
    body: str


def load_source_articles(path: str | Path) -> list[SourceArticle]:
    source_path = Path(path)
    if not source_path.exists():
        raise FileNotFoundError(f"Articles file does not exist: {source_path}")

    with pa.memory_map(str(source_path), "r") as source:
        table = ipc.open_file(source).read_all()

    missing = REQUIRED_COLUMNS - set(table.column_names)
    if missing:
        raise ValueError(f"Missing required columns in {source_path}: {sorted(missing)}")

    columns = {
        name: table.column(name).combine_chunks().to_pylist()
        for name in REQUIRED_COLUMNS
    }
    articles = [
        SourceArticle(
            article_id=str(article_id),
            title="" if title is None else str(title),
            body="" if body is None else str(body),
        )
        for article_id, title, body in zip(
            columns["article_id"],
            columns["title"],
            columns["body"],
            strict=True,
        )
    ]
    if len({article.article_id for article in articles}) != len(articles):
        raise ValueError("article_id values must be unique")
    return sorted(
        articles,
        key=lambda article: _sortable_id(article.article_id),
    )


class CorpusBuilder:
    def __init__(self, config: PreprocessingConfig) -> None:
        self.config = config
        self.parser = HtmlArticleParser(config.html)
        self.chunker = Chunker(config.chunking)

    def build(
        self,
        articles_path: str | Path,
        output_dir: str | Path,
    ) -> dict[str, Any]:
        source_articles = load_source_articles(articles_path)
        valid_ids = {article.article_id for article in source_articles}
        processed_articles: list[ProcessedArticle] = []
        chunks: list[ArticleChunk] = []

        LOGGER.info("Loaded %d source articles", len(source_articles))
        for index, source in enumerate(source_articles, start=1):
            article = self.parser.parse(source.article_id, source.title, source.body)
            article.links = self._annotate_internal_targets(
                article.links,
                valid_ids,
                article.article_id,
            )
            article.outgoing_article_ids = sorted(
                {
                    link.target_article_id
                    for link in article.links
                    if link.target_article_id is not None
                },
                key=_sortable_id,
            )
            article_chunks = self.chunker.chunk_article(article)
            processed_articles.append(article)
            chunks.extend(article_chunks)
            if index % 100 == 0 or index == len(source_articles):
                LOGGER.info(
                    "Processed %d/%d articles; %d chunks so far",
                    index,
                    len(source_articles),
                    len(chunks),
                )

        if len(processed_articles) != len(source_articles):
            raise RuntimeError("Article count changed during preprocessing")
        if {article.article_id for article in processed_articles} != valid_ids:
            raise RuntimeError("One or more source articles were lost")

        target_dir = Path(output_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        self._write_jsonl(
            target_dir / "articles_clean.jsonl",
            (article.to_dict() for article in processed_articles),
        )
        self._write_jsonl(
            target_dir / "article_chunks.jsonl",
            (chunk.to_dict() for chunk in chunks),
        )
        self._write_json(
            target_dir / "article_links.json",
            self._link_graph(processed_articles),
        )

        stats = self._build_stats(processed_articles, chunks)
        self._write_json(target_dir / "corpus_stats.json", stats)
        LOGGER.info("Wrote corpus artifacts to %s", target_dir)
        return stats

    @staticmethod
    def _annotate_internal_targets(
        links: list[ArticleLink],
        valid_ids: set[str],
        source_article_id: str,
    ) -> list[ArticleLink]:
        annotated: list[ArticleLink] = []
        for link in links:
            target = link.target_article_id
            if target == source_article_id:
                target = None
            annotated.append(
                ArticleLink(
                    href=link.href,
                    text=link.text,
                    target_article_id=target,
                    target_in_corpus=target in valid_ids if target is not None else None,
                )
            )
        return annotated

    @staticmethod
    def _write_jsonl(path: Path, records: Any) -> None:
        temporary = path.with_suffix(path.suffix + ".tmp")
        with temporary.open("w", encoding="utf-8") as stream:
            for record in records:
                stream.write(json.dumps(record, ensure_ascii=False, sort_keys=False))
                stream.write("\n")
        temporary.replace(path)

    @staticmethod
    def _write_json(path: Path, value: Any) -> None:
        temporary = path.with_suffix(path.suffix + ".tmp")
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True)
            stream.write("\n")
        temporary.replace(path)

    @staticmethod
    def _link_graph(articles: list[ProcessedArticle]) -> dict[str, list[dict[str, str]]]:
        graph: dict[str, list[dict[str, str]]] = {}
        for article in articles:
            graph[article.article_id] = [
                {
                    "article_id": link.target_article_id,
                    "text": link.text,
                    "href": link.href,
                    "target_in_corpus": bool(link.target_in_corpus),
                }
                for link in article.links
                if link.target_article_id is not None
            ]
        return graph

    def _build_stats(
        self,
        articles: list[ProcessedArticle],
        chunks: list[ArticleChunk],
    ) -> dict[str, Any]:
        token_counts = [chunk.token_count for chunk in chunks]
        internal_link_count = sum(
            1
            for article in articles
            for link in article.links
            if link.target_article_id is not None
        )
        unique_edges = {
            (article.article_id, target)
            for article in articles
            for target in article.outgoing_article_ids
        }
        chunk_stats = {
            "mean": round(statistics.fmean(token_counts), 3) if token_counts else 0,
            "median": statistics.median(token_counts) if token_counts else 0,
            "min": min(token_counts) if token_counts else 0,
            "max": max(token_counts) if token_counts else 0,
        }
        examples = [
            {
                "article_id": article.article_id,
                "title": article.title,
                "clean_text_preview": article.clean_text[:300],
                "block_count": len(article.blocks),
                "chunk_count": sum(
                    1 for chunk in chunks if chunk.article_id == article.article_id
                ),
                "outgoing_article_ids": article.outgoing_article_ids[:10],
            }
            for article in articles[:5]
        ]
        return {
            "article_count": len(articles),
            "chunk_count": len(chunks),
            "chunk_token_count": chunk_stats,
            "internal_link_count": internal_link_count,
            "unique_internal_edge_count": len(unique_edges),
            "articles_without_title": sum(not article.title for article in articles),
            "empty_articles": sum(not article.clean_text for article in articles),
            "chunks_below_min_tokens": sum(
                count < self.config.chunking.min_tokens for count in token_counts
            ),
            "chunks_above_max_tokens": sum(
                count > self.config.chunking.max_tokens for count in token_counts
            ),
            "chunking_config": {
                "min_tokens": self.config.chunking.min_tokens,
                "target_tokens": self.config.chunking.target_tokens,
                "max_tokens": self.config.chunking.max_tokens,
                "overlap_min_tokens": self.config.chunking.overlap_min_tokens,
                "overlap_target_tokens": self.config.chunking.overlap_target_tokens,
                "overlap_max_tokens": self.config.chunking.overlap_max_tokens,
                "min_chunk_tokens": self.config.chunking.min_chunk_tokens,
            },
            "sample_articles": examples,
        }


def _sortable_id(value: str) -> tuple[int, int | str]:
    return (0, int(value)) if value.isdigit() else (1, value)

from __future__ import annotations

import re
from dataclasses import dataclass

from src.data.models import ArticleChunk, ProcessedArticle, StructuralBlock

TOKEN_RE = re.compile(r"<[A-Z][A-Z0-9_:-]*>|[\w]+(?:[-'][\w]+)*|[^\w\s]", re.UNICODE)
SENTENCE_BOUNDARY_RE = re.compile(
    r"(?<=[.!?…])\s+(?=[A-ZА-ЯЁ0-9«\"(\[])|(?:\n+)",
    re.UNICODE,
)


@dataclass(frozen=True, slots=True)
class ChunkingConfig:
    min_tokens: int = 180
    target_tokens: int = 240
    max_tokens: int = 300
    overlap_min_tokens: int = 40
    overlap_target_tokens: int = 50
    overlap_max_tokens: int = 60
    min_chunk_tokens: int = 5

    def __post_init__(self) -> None:
        if not (0 < self.min_tokens <= self.target_tokens <= self.max_tokens):
            raise ValueError("Expected 0 < min_tokens <= target_tokens <= max_tokens")
        if not (
            0
            <= self.overlap_min_tokens
            <= self.overlap_target_tokens
            <= self.overlap_max_tokens
            < self.max_tokens
        ):
            raise ValueError("Invalid overlap token limits")
        if self.min_chunk_tokens < 1:
            raise ValueError("min_chunk_tokens must be positive")


@dataclass(slots=True)
class _Unit:
    text: str
    breadcrumb: list[str]
    block_ids: list[int]


class Chunker:
    """Create deterministic chunks while preferring original HTML boundaries."""

    def __init__(self, config: ChunkingConfig | None = None) -> None:
        self.config = config or ChunkingConfig()

    @staticmethod
    def tokenize(text: str) -> list[str]:
        return TOKEN_RE.findall(text)

    @classmethod
    def count_tokens(cls, text: str) -> int:
        return len(cls.tokenize(text))

    def chunk_article(self, article: ProcessedArticle) -> list[ArticleChunk]:
        blocks = article.blocks
        if not blocks:
            fallback_text = article.clean_text or article.title or "[Пустая статья]"
            blocks = [
                StructuralBlock(
                    block_id=0,
                    block_type="fallback",
                    breadcrumb=[],
                    text=fallback_text,
                )
            ]

        units: list[_Unit] = []
        for block in blocks:
            units.extend(self._split_block(article.title, block))

        chunks: list[ArticleChunk] = []
        next_unit_index = 0
        overlap_text = ""
        overlap_block_ids: list[int] = []

        while next_unit_index < len(units):
            new_units: list[_Unit] = []
            chunk_text_parts = [overlap_text] if overlap_text else []
            chunk_block_ids = list(overlap_block_ids)
            candidate_breadcrumb = list(units[next_unit_index].breadcrumb)

            while next_unit_index < len(units):
                unit = units[next_unit_index]
                proposed_breadcrumb = self._common_breadcrumb(
                    [candidate_breadcrumb, unit.breadcrumb]
                )
                proposed_parts = chunk_text_parts + [unit.text]
                proposed_text = "\n".join(part for part in proposed_parts if part)
                proposed_context = self._with_context(
                    article.title,
                    proposed_breadcrumb,
                    proposed_text,
                )
                if new_units and self.count_tokens(proposed_context) > self.config.max_tokens:
                    break
                if not new_units and self.count_tokens(proposed_context) > self.config.max_tokens:
                    existing_text = "\n".join(part for part in chunk_text_parts if part)
                    existing_context = self._with_context(
                        article.title,
                        proposed_breadcrumb,
                        existing_text,
                    )
                    available = max(
                        1,
                        self.config.max_tokens - self.count_tokens(existing_context),
                    )
                    emergency_parts = self._split_by_token_spans(unit.text, max(1, available))
                    first_part = emergency_parts[0]
                    units[next_unit_index] = _Unit(
                        text=first_part,
                        breadcrumb=unit.breadcrumb,
                        block_ids=unit.block_ids,
                    )
                    for remainder in reversed(emergency_parts[1:]):
                        units.insert(
                            next_unit_index + 1,
                            _Unit(
                                text=remainder,
                                breadcrumb=unit.breadcrumb,
                                block_ids=unit.block_ids,
                            ),
                        )
                    unit = units[next_unit_index]
                    proposed_parts = chunk_text_parts + [unit.text]
                    proposed_text = "\n".join(part for part in proposed_parts if part)

                chunk_text_parts.append(unit.text)
                new_units.append(unit)
                chunk_block_ids.extend(unit.block_ids)
                candidate_breadcrumb = self._common_breadcrumb(
                    [candidate_breadcrumb, unit.breadcrumb]
                )
                next_unit_index += 1

                current_text = "\n".join(part for part in chunk_text_parts if part)
                current_count = self.count_tokens(
                    self._with_context(article.title, candidate_breadcrumb, current_text)
                )
                if current_count >= self.config.target_tokens:
                    if next_unit_index >= len(units):
                        break
                    next_unit = units[next_unit_index]
                    if next_unit.breadcrumb != new_units[-1].breadcrumb:
                        break

            text = "\n".join(part for part in chunk_text_parts if part).strip()
            if not text:
                text = article.title or "[Пустая статья]"
            breadcrumb = candidate_breadcrumb
            text_with_context = self._with_context(article.title, breadcrumb, text)
            chunks.append(
                ArticleChunk(
                    article_id=article.article_id,
                    chunk_id=f"{article.article_id}_{len(chunks):04d}",
                    title=article.title,
                    breadcrumb=breadcrumb,
                    text=text,
                    text_with_context=text_with_context,
                    token_count=self.count_tokens(text_with_context),
                    block_ids=self._unique_in_order(chunk_block_ids),
                )
            )

            if next_unit_index < len(units):
                overlap_text = self._make_overlap(text)
                overlap_block_ids = self._block_ids_for_overlap(
                    new_units,
                    previous_overlap_block_ids=overlap_block_ids,
                    overlap_text=overlap_text,
                    previous_overlap_text=chunk_text_parts[0] if chunk_text_parts and chunks[:-1] else "",
                )
                next_context = self._with_context(
                    article.title,
                    units[next_unit_index].breadcrumb,
                    "\n".join(part for part in (overlap_text, units[next_unit_index].text) if part),
                )
                if self.count_tokens(next_context) > self.config.max_tokens:
                    overlap_text = self._truncate_to_last_tokens(
                        overlap_text,
                        max(0, self.config.overlap_min_tokens),
                    )
            else:
                overlap_text = ""
                overlap_block_ids = []

        chunks = self._merge_short_tail(article, chunks)
        for index, chunk in enumerate(chunks):
            chunk.chunk_id = f"{article.article_id}_{index:04d}"
        return chunks

    def _split_block(self, title: str, block: StructuralBlock) -> list[_Unit]:
        available = self._available_text_tokens(title, block.breadcrumb)
        if self.count_tokens(block.text) <= available:
            return [_Unit(block.text, list(block.breadcrumb), [block.block_id])]

        sentences = [
            sentence.strip()
            for sentence in SENTENCE_BOUNDARY_RE.split(block.text)
            if sentence.strip()
        ]
        if not sentences:
            sentences = [block.text]

        parts: list[str] = []
        current: list[str] = []
        for sentence in sentences:
            if self.count_tokens(sentence) > available:
                if current:
                    parts.append(" ".join(current).strip())
                    current = []
                parts.extend(self._split_by_token_spans(sentence, available))
                continue
            proposed = " ".join(current + [sentence]).strip()
            if current and self.count_tokens(proposed) > available:
                parts.append(" ".join(current).strip())
                current = [sentence]
            else:
                current.append(sentence)
        if current:
            parts.append(" ".join(current).strip())

        return [
            _Unit(text=part, breadcrumb=list(block.breadcrumb), block_ids=[block.block_id])
            for part in parts
            if part
        ]

    def _available_text_tokens(self, title: str, breadcrumb: list[str]) -> int:
        context_only = self._with_context(title, breadcrumb, "")
        return max(1, self.config.max_tokens - self.count_tokens(context_only))

    @staticmethod
    def _with_context(title: str, breadcrumb: list[str], text: str) -> str:
        parts: list[str] = []
        if title:
            parts.append(f"Заголовок: {title}")
        if breadcrumb:
            parts.append(f"Раздел: {' > '.join(breadcrumb)}")
        if text:
            parts.append(text)
        return "\n".join(parts).strip()

    def _make_overlap(self, text: str) -> str:
        if self.config.overlap_target_tokens == 0:
            return ""
        sentences = [
            sentence.strip()
            for sentence in SENTENCE_BOUNDARY_RE.split(text)
            if sentence.strip()
        ]
        selected: list[str] = []
        selected_count = 0
        for sentence in reversed(sentences):
            sentence_count = self.count_tokens(sentence)
            if selected and selected_count + sentence_count > self.config.overlap_max_tokens:
                break
            if sentence_count > self.config.overlap_max_tokens:
                return self._truncate_to_last_tokens(
                    sentence,
                    self.config.overlap_target_tokens,
                )
            selected.insert(0, sentence)
            selected_count += sentence_count
            if selected_count >= self.config.overlap_target_tokens:
                break

        overlap = " ".join(selected).strip()
        overlap_count = self.count_tokens(overlap)
        if overlap_count < self.config.overlap_min_tokens:
            return self._truncate_to_last_tokens(text, self.config.overlap_target_tokens)
        if overlap_count > self.config.overlap_max_tokens:
            return self._truncate_to_last_tokens(overlap, self.config.overlap_max_tokens)
        return overlap

    def _truncate_to_last_tokens(self, text: str, token_limit: int) -> str:
        if token_limit <= 0:
            return ""
        matches = list(TOKEN_RE.finditer(text))
        if len(matches) <= token_limit:
            return text.strip()
        return text[matches[-token_limit].start() :].strip()

    @staticmethod
    def _split_by_token_spans(text: str, token_limit: int) -> list[str]:
        matches = list(TOKEN_RE.finditer(text))
        if not matches:
            return [text.strip()] if text.strip() else []
        parts: list[str] = []
        for start in range(0, len(matches), token_limit):
            group = matches[start : start + token_limit]
            parts.append(text[group[0].start() : group[-1].end()].strip())
        return [part for part in parts if part]

    @staticmethod
    def _common_breadcrumb(breadcrumbs: list[list[str]]) -> list[str]:
        non_empty = [breadcrumb for breadcrumb in breadcrumbs if breadcrumb]
        if not non_empty:
            return []
        common: list[str] = []
        for values in zip(*non_empty):
            if len(set(values)) != 1:
                break
            common.append(values[0])
        return common

    @staticmethod
    def _unique_in_order(values: list[int]) -> list[int]:
        seen: set[int] = set()
        result: list[int] = []
        for value in values:
            if value not in seen:
                seen.add(value)
                result.append(value)
        return result

    def _block_ids_for_overlap(
        self,
        new_units: list[_Unit],
        previous_overlap_block_ids: list[int],
        overlap_text: str,
        previous_overlap_text: str,
    ) -> list[int]:
        remaining = self.count_tokens(overlap_text)
        values: list[int] = []
        for unit in reversed(new_units):
            values[0:0] = unit.block_ids
            remaining -= self.count_tokens(unit.text)
            if remaining <= 0:
                break
        if remaining > 0 and previous_overlap_text:
            values[0:0] = previous_overlap_block_ids
        return self._unique_in_order(values)

    def _merge_short_tail(
        self,
        article: ProcessedArticle,
        chunks: list[ArticleChunk],
    ) -> list[ArticleChunk]:
        while len(chunks) > 1 and chunks[-1].token_count < self.config.min_tokens:
            previous = chunks[-2]
            tail = chunks[-1]
            expected_overlap = self._make_overlap(previous.text)
            unique_tail = tail.text
            if expected_overlap and unique_tail.startswith(expected_overlap):
                unique_tail = unique_tail[len(expected_overlap) :].lstrip()
            merged_text = "\n".join(
                part for part in (previous.text, unique_tail) if part
            ).strip()
            merged_breadcrumb = self._common_breadcrumb(
                [previous.breadcrumb, tail.breadcrumb]
            )
            merged_context = self._with_context(
                article.title,
                merged_breadcrumb,
                merged_text,
            )
            merged_count = self.count_tokens(merged_context)
            if merged_count <= self.config.max_tokens:
                chunks[-2] = ArticleChunk(
                    article_id=article.article_id,
                    chunk_id=previous.chunk_id,
                    title=article.title,
                    breadcrumb=merged_breadcrumb,
                    text=merged_text,
                    text_with_context=merged_context,
                    token_count=merged_count,
                    block_ids=self._unique_in_order(previous.block_ids + tail.block_ids),
                )
                chunks.pop()
                continue

            rebalanced = self._rebalance_pair(article, previous, tail, merged_text)
            if rebalanced is None:
                break
            chunks[-2:] = list(rebalanced)
            break
        return chunks

    def _rebalance_pair(
        self,
        article: ProcessedArticle,
        previous: ArticleChunk,
        tail: ArticleChunk,
        combined_text: str,
    ) -> tuple[ArticleChunk, ArticleChunk] | None:
        semantic_positions = {
            match.end()
            for match in SENTENCE_BOUNDARY_RE.finditer(combined_text)
            if 0 < match.end() < len(combined_text)
        }
        semantic_result = self._best_pair_split(
            article,
            previous,
            tail,
            combined_text,
            semantic_positions,
        )
        if semantic_result is not None:
            return semantic_result

        token_positions = {
            match.start()
            for match in TOKEN_RE.finditer(combined_text)
            if 0 < match.start() < len(combined_text)
        }
        return self._best_pair_split(
            article,
            previous,
            tail,
            combined_text,
            token_positions,
        )

    def _best_pair_split(
        self,
        article: ProcessedArticle,
        previous: ArticleChunk,
        tail: ArticleChunk,
        combined_text: str,
        positions: set[int],
    ) -> tuple[ArticleChunk, ArticleChunk] | None:
        best: tuple[int, ArticleChunk, ArticleChunk] | None = None
        block_ids = self._unique_in_order(previous.block_ids + tail.block_ids)
        for position in positions:
            first_text = combined_text[:position].rstrip()
            unique_second = combined_text[position:].lstrip()
            if not first_text or not unique_second:
                continue
            overlap = self._make_overlap(first_text)
            second_text = "\n".join(
                part for part in (overlap, unique_second) if part
            ).strip()
            first_context = self._with_context(
                article.title,
                previous.breadcrumb,
                first_text,
            )
            second_context = self._with_context(
                article.title,
                tail.breadcrumb,
                second_text,
            )
            first_count = self.count_tokens(first_context)
            second_count = self.count_tokens(second_context)
            if not (
                self.config.min_tokens <= first_count <= self.config.max_tokens
                and self.config.min_tokens <= second_count <= self.config.max_tokens
            ):
                continue
            score = (
                abs(first_count - self.config.target_tokens)
                + abs(second_count - self.config.target_tokens)
            )
            first_chunk = ArticleChunk(
                article_id=article.article_id,
                chunk_id=previous.chunk_id,
                title=article.title,
                breadcrumb=list(previous.breadcrumb),
                text=first_text,
                text_with_context=first_context,
                token_count=first_count,
                block_ids=list(block_ids),
            )
            second_chunk = ArticleChunk(
                article_id=article.article_id,
                chunk_id=tail.chunk_id,
                title=article.title,
                breadcrumb=list(tail.breadcrumb),
                text=second_text,
                text_with_context=second_context,
                token_count=second_count,
                block_ids=list(block_ids),
            )
            if best is None or score < best[0]:
                best = (score, first_chunk, second_chunk)
        if best is None:
            return None
        return best[1], best[2]

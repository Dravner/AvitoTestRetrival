from __future__ import annotations

import html
import re
from dataclasses import dataclass, field

from bs4 import BeautifulSoup

try:
    import snowballstemmer
except ImportError:  # pragma: no cover - exercised only in incomplete environments.
    snowballstemmer = None

PLACEHOLDER_RE = re.compile(r"<[A-Z][A-Z0-9_:-]*>")
TOKEN_RE = re.compile(
    r"<[A-Z][A-Z0-9_:-]*>|[0-9A-Za-zА-Яа-яЁё]+(?:-[0-9A-Za-zА-Яа-яЁё]+)*",
    re.UNICODE,
)
SPACE_RE = re.compile(r"\s+")
CYRILLIC_RE = re.compile(r"^[а-яё-]+$")

DEFAULT_RUSSIAN_STOPWORDS = frozenset(
    {
        "а",
        "без",
        "более",
        "бы",
        "был",
        "была",
        "были",
        "было",
        "быть",
        "в",
        "вам",
        "вас",
        "весь",
        "во",
        "вот",
        "все",
        "всего",
        "вы",
        "где",
        "да",
        "даже",
        "для",
        "до",
        "его",
        "ее",
        "если",
        "есть",
        "еще",
        "же",
        "за",
        "здесь",
        "и",
        "из",
        "или",
        "им",
        "их",
        "к",
        "как",
        "ко",
        "когда",
        "кто",
        "ли",
        "либо",
        "мне",
        "может",
        "мы",
        "на",
        "над",
        "надо",
        "наш",
        "не",
        "него",
        "нее",
        "нет",
        "ни",
        "но",
        "ну",
        "о",
        "об",
        "однако",
        "он",
        "она",
        "они",
        "оно",
        "от",
        "очень",
        "по",
        "под",
        "при",
        "про",
        "с",
        "со",
        "так",
        "также",
        "такой",
        "там",
        "те",
        "тем",
        "то",
        "того",
        "тоже",
        "той",
        "только",
        "том",
        "ты",
        "у",
        "уже",
        "что",
        "чтобы",
        "эта",
        "эти",
        "это",
        "я",
    }
)


@dataclass(frozen=True, slots=True)
class TokenizerConfig:
    lowercase: bool = True
    normalize_yo: bool = True
    preserve_numbers: bool = True
    preserve_placeholders: bool = True
    hyphen_mode: str = "both"
    min_token_length: int = 1
    keep_short_tokens: tuple[str, ...] = field(default_factory=tuple)
    use_stopwords: bool = False
    stopwords: tuple[str, ...] = field(default_factory=tuple)
    stemming: bool = False

    def __post_init__(self) -> None:
        if self.hyphen_mode not in {"preserve", "split", "both"}:
            raise ValueError("hyphen_mode must be preserve, split, or both")
        if self.min_token_length < 1:
            raise ValueError("min_token_length must be positive")

    @classmethod
    def from_dict(cls, values: dict[str, object]) -> "TokenizerConfig":
        data = dict(values)
        data["keep_short_tokens"] = tuple(data.get("keep_short_tokens") or ())
        data["stopwords"] = tuple(data.get("stopwords") or ())
        return cls(**data)


class LexicalTokenizer:
    """Shared normalization for lexical documents and user queries."""

    def __init__(self, config: TokenizerConfig | None = None) -> None:
        self.config = config or TokenizerConfig()
        configured_stopwords = set(self.config.stopwords)
        self.stopwords = (
            configured_stopwords or set(DEFAULT_RUSSIAN_STOPWORDS)
            if self.config.use_stopwords
            else set()
        )
        self.keep_short_tokens = set(self.config.keep_short_tokens)
        if self.config.stemming:
            if snowballstemmer is None:
                raise RuntimeError(
                    "snowballstemmer is required for the experimental stemmed index"
                )
            self._stemmer = snowballstemmer.stemmer("russian")
        else:
            self._stemmer = None

    def tokenize(self, text: str | None) -> list[str]:
        normalized = self.normalize_text(text)
        result: list[str] = []
        for match in TOKEN_RE.finditer(normalized):
            token = match.group(0)
            if self._is_placeholder(token):
                if self.config.preserve_placeholders:
                    result.append(token)
                continue

            candidates = self._hyphen_candidates(token)
            for candidate in candidates:
                if candidate.isdigit() and not self.config.preserve_numbers:
                    continue
                if not self._keep_token(candidate):
                    continue
                if candidate in self.stopwords:
                    continue
                result.append(self._stem(candidate))
        return result

    def __getstate__(self) -> dict[str, TokenizerConfig]:
        # Derived sets and the Snowball object are reconstructed to keep pickle
        # output independent of hash-randomized set iteration order.
        return {"config": self.config}

    def __setstate__(self, state: dict[str, TokenizerConfig]) -> None:
        self.__init__(state["config"])

    def normalize_text(self, text: str | None) -> str:
        value = "" if text is None else str(text)
        placeholders: dict[str, str] = {}

        def protect(match: re.Match[str]) -> str:
            sentinel = f"PLACEHOLDERSENTINEL{len(placeholders)}TOKEN"
            placeholders[sentinel] = match.group(0)
            return sentinel

        if self.config.preserve_placeholders:
            value = PLACEHOLDER_RE.sub(protect, value)
        value = BeautifulSoup(value, "html.parser").get_text(" ")
        value = html.unescape(value)
        value = value.replace("\xa0", " ").replace("\u200b", " ")
        value = SPACE_RE.sub(" ", value).strip()
        if self.config.lowercase:
            value = value.lower()
        if self.config.normalize_yo:
            value = value.replace("ё", "е").replace("Ё", "Е")
        for sentinel, placeholder in placeholders.items():
            normalized_placeholder = placeholder
            if self.config.lowercase:
                normalized_placeholder = placeholder.upper()
            value = value.replace(sentinel.lower(), normalized_placeholder)
            value = value.replace(sentinel, normalized_placeholder)
        return value

    def _hyphen_candidates(self, token: str) -> list[str]:
        if "-" not in token:
            return [token]
        parts = [part for part in token.split("-") if part]
        if self.config.hyphen_mode == "preserve":
            return [token]
        if self.config.hyphen_mode == "split":
            return parts
        return [token, *parts]

    def _keep_token(self, token: str) -> bool:
        if token.isdigit():
            return True
        return len(token) >= self.config.min_token_length or token in self.keep_short_tokens

    def _stem(self, token: str) -> str:
        if self._stemmer is None or not CYRILLIC_RE.fullmatch(token):
            return token
        if "-" not in token:
            return self._stemmer.stemWord(token)
        return "-".join(self._stemmer.stemWord(part) for part in token.split("-"))

    @staticmethod
    def _is_placeholder(token: str) -> bool:
        return bool(PLACEHOLDER_RE.fullmatch(token))

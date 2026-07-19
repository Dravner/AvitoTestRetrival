from src.retrieval.lexical_tokenizer import LexicalTokenizer, TokenizerConfig


def test_normalization_preserves_numbers_placeholders_and_hyphens() -> None:
    tokenizer = LexicalTokenizer(
        TokenizerConfig(
            normalize_yo=True,
            hyphen_mode="both",
            min_token_length=1,
        )
    )
    tokens = tokenizer.tokenize(
        "<p>Ёлка стоит 25 000 ₽ до <DATE>, нужен бизнес-профиль.</p>"
    )

    assert "елка" in tokens
    assert "25" in tokens
    assert "000" in tokens
    assert "<DATE>" in tokens
    assert "бизнес-профиль" in tokens
    assert "бизнес" in tokens
    assert "профиль" in tokens
    assert "p" not in tokens


def test_yo_normalization_and_stopwords_are_configurable() -> None:
    keep = LexicalTokenizer(
        TokenizerConfig(normalize_yo=False, use_stopwords=False)
    )
    remove = LexicalTokenizer(
        TokenizerConfig(normalize_yo=True, use_stopwords=True)
    )

    assert keep.tokenize("Ёлка и профиль") == ["ёлка", "и", "профиль"]
    assert remove.tokenize("Ёлка и профиль") == ["елка", "профиль"]


def test_short_meaningful_tokens_can_be_kept() -> None:
    tokenizer = LexicalTokenizer(
        TokenizerConfig(
            min_token_length=2,
            keep_short_tokens=("я", "в"),
        )
    )

    assert tokenizer.tokenize("я в к дом") == ["я", "в", "дом"]


def test_stemming_is_an_explicit_separate_channel() -> None:
    raw = LexicalTokenizer(TokenizerConfig(stemming=False))
    stemmed = LexicalTokenizer(TokenizerConfig(stemming=True))

    assert raw.tokenize("доставкой доставки") == ["доставкой", "доставки"]
    assert stemmed.tokenize("доставкой доставки") == ["доставк", "доставк"]


from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def load_articles(
    path: str | Path,
) -> dict[str, dict[str, Any]]:
    return {
        str(row["article_id"]): row
        for row in load_jsonl(path)
    }


def load_chunks(path: str | Path) -> list[dict[str, Any]]:
    return load_jsonl(path)

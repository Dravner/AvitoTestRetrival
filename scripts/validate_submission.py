from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from src.ensemble.submission_builder import validate_submission_frame
from src.retrieval.evaluation import load_queries
from src.data.corpus_io import load_articles


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Validate final answer.csv format and identifiers."
    )
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--submission-path", type=Path)
    args = parser.parse_args()
    config: dict[str, Any] = yaml.safe_load(
        args.config.read_text(encoding="utf-8")
    )
    output_dir = Path(config["paths"]["output_dir"])
    path = args.submission_path or output_dir / "submission.csv"
    submission = pd.read_csv(path, dtype={"answer": str})
    test = load_queries(config["paths"]["test"])
    articles = load_articles(
        "artifacts/corpus/articles_clean.jsonl"
    )
    result = validate_submission_frame(
        submission,
        expected_query_ids=[record.query_id for record in test],
        valid_article_ids=articles,
        top_k=int(config["top_k"]),
        require_exact_top_k=True,
    )
    result["path"] = str(path)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from src.retrieval.article_score_aggregation import AggregationConfig
from src.retrieval.bm25_plus import BM25PlusRetriever
from src.retrieval.evaluation import (
    load_queries,
    write_candidates,
    write_features_parquet,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Retrieve BM25 article candidates.")
    parser.add_argument("--queries-path", required=True, type=Path)
    parser.add_argument("--index-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--split", choices=("calibration", "test"), default="test")
    parser.add_argument(
        "--best-config",
        type=Path,
        default=Path("artifacts/retrieval/bm25/best_config.json"),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    with args.best_config.open("r", encoding="utf-8") as stream:
        best = json.load(stream)
    retriever = BM25PlusRetriever.load(
        args.index_dir / f"{best['tokenizer']}.pkl"
    )
    retriever.use_bm25_plus = str(best["scoring"]).startswith("bm25_plus")
    retriever.delta_override = best.get("delta")
    retriever.aggregation_config = AggregationConfig(
        chunk_score_threshold=retriever.aggregation_config.chunk_score_threshold,
        best_chunk_count=retriever.aggregation_config.best_chunk_count,
        weights={
            str(name): float(weight)
            for name, weight in best["weights"].items()
        },
    )
    records = load_queries(args.queries_path)
    top_k = int(best["candidate_top_k"])
    results = {
        record.query_id: retriever.search(record.query_text, top_k)
        for record in records
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_candidates(
        args.output_dir / f"{args.split}_candidates.jsonl",
        records,
        results,
    )
    write_features_parquet(
        args.output_dir / f"{args.split}_features.parquet",
        records,
        results,
    )
    print(
        json.dumps(
            {
                "query_count": len(records),
                "candidate_top_k": top_k,
                "tokenizer": best["tokenizer"],
                "scoring": best["scoring"],
                "experiment": best["experiment"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

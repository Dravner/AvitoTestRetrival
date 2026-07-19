from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from src.retrieval.char_tfidf import CharTfidfRetriever
from src.retrieval.evaluation import (
    load_queries,
    write_candidates,
    write_features_parquet,
)
from src.retrieval.retrieval_fusion import (
    load_bm25_score_batch,
    rank_fusion,
    score_fusion,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Retrieve fused char TF-IDF + BM25+ candidates."
    )
    parser.add_argument("--queries-path", required=True, type=Path)
    parser.add_argument("--index-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--split", choices=("calibration", "test"), default="test")
    parser.add_argument(
        "--best-config",
        type=Path,
        default=Path("artifacts/retrieval/char_tfidf/best_config.json"),
    )
    parser.add_argument(
        "--bm25-index-dir",
        type=Path,
        default=Path("artifacts/retrieval/bm25/index"),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    best = json.loads(args.best_config.read_text(encoding="utf-8"))
    records = load_queries(args.queries_path)
    retriever = CharTfidfRetriever.load(
        args.index_dir,
        str(best["index_variant"]),
    )
    batch = retriever.batch_extract_features(
        [record.query_text for record in records]
    )
    char_scores = batch.combined_scores(
        {
            str(name): float(weight)
            for name, weight in best["char_weights"].items()
        }
    )
    bm25_scores, bm25_arrays, _ = load_bm25_score_batch(
        records,
        batch.article_ids,
        args.bm25_index_dir,
        best["bm25_best_config"],
    )
    if best["fusion_method"] == "normalized_score":
        fused, fusion_arrays = score_fusion(
            bm25_scores,
            char_scores,
            float(best["char_weight"]),
        )
    else:
        fused, fusion_arrays = rank_fusion(
            bm25_scores,
            char_scores,
            float(best["char_weight"]),
            int(best["rank_constant"]),
        )
    extra_arrays = {
        **bm25_arrays,
        "char_combined_score": char_scores,
        **fusion_arrays,
    }
    top_k = int(best["candidate_top_k"])
    results = {
        record.query_id: batch.results_from_scores(
            query_index=index,
            score_matrix=fused,
            top_k=top_k,
            extra_feature_arrays=extra_arrays,
        )
        for index, record in enumerate(records)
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
                "index_variant": best["index_variant"],
                "char_experiment": best["char_experiment"],
                "fusion_method": best["fusion_method"],
                "char_weight": best["char_weight"],
                "rank_constant": best["rank_constant"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


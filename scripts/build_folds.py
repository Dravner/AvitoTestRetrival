from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from src.retrieval.evaluation import load_queries
from src.validation.folds import (
    assert_no_fold_overlap,
    build_fold_assignments,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build reusable CV folds.")
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    raw = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    records = load_queries(raw["calibration_path"])
    assignments, methods = build_fold_assignments(
        records,
        folds=int(raw["folds"]),
        random_state=int(raw["random_state"]),
        group_clusters=int(raw["group_clusters"]),
    )
    rows = [asdict(value) for value in assignments]
    output_dir = Path(raw["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / "fold_assignments.parquet"
    pq.write_table(pa.Table.from_pylist(rows), target, compression="zstd")
    for name in ("random_fold", "grouped_fold"):
        assert_no_fold_overlap(
            pa.Table.from_pylist(rows)[name].to_numpy(),
            int(raw["folds"]),
        )
    manifest = {
        "folds": int(raw["folds"]),
        "query_count": len(records),
        **methods,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

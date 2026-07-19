from __future__ import annotations

import argparse
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Remove reproducible generated artifacts and caches."
    )
    parser.add_argument(
        "--include-model-cache",
        action="store_true",
        help="Also remove the local Hugging Face model cache.",
    )
    args = parser.parse_args()
    targets = [
        ROOT / "artifacts",
        ROOT / "catboost_info",
        ROOT / ".pytest_cache",
    ]
    if args.include_model_cache:
        targets.append(ROOT / ".cache")
    for target in targets:
        if target.exists():
            shutil.rmtree(target)
            print(f"removed {target.relative_to(ROOT)}")
    for directory in ROOT.rglob("__pycache__"):
        shutil.rmtree(directory)
    for file_path in ROOT.rglob("*.py[co]"):
        file_path.unlink()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

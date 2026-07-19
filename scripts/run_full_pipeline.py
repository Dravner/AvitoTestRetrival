from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Iterable

import yaml


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
LOGGER = logging.getLogger("full_pipeline")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run the cached end-to-end retrieval/LTR pipeline."
    )
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    config: dict[str, Any] = yaml.safe_load(
        args.config.read_text(encoding="utf-8")
    )
    check_required_inputs(config["required_inputs"])
    started = time.perf_counter()
    results = [
        run_stage(stage, force=args.force)
        for stage in config["stages"]
    ]
    elapsed = time.perf_counter() - started
    report_path = Path(config["pipeline"]["report_path"])
    write_report(report_path, results, elapsed)
    summary = {
        "pipeline": config["pipeline"]["name"],
        "elapsed_seconds": elapsed,
        "stages": results,
        "submission": config["pipeline"]["final_submission"],
        "report": str(report_path),
    }
    output = report_path.parent / "pipeline_run.json"
    output.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def check_required_inputs(paths: Iterable[str]) -> None:
    missing = [path for path in paths if not Path(path).exists()]
    if missing:
        raise FileNotFoundError(
            "Missing pipeline inputs: " + ", ".join(missing)
        )


def run_stage(
    stage: dict[str, Any],
    *,
    force: bool,
) -> dict[str, Any]:
    name = str(stage["name"])
    outputs = [Path(path) for path in stage.get("outputs", [])]
    if (
        not force
        and outputs
        and all(artifact_is_valid(path) for path in outputs)
    ):
        LOGGER.info("stage=%s status=cached", name)
        return {
            "name": name,
            "status": "cached",
            "heavy": bool(stage.get("heavy", False)),
            "elapsed_seconds": 0.0,
        }
    started = time.perf_counter()
    for raw_command in stage.get("commands", []):
        command = [str(value) for value in raw_command]
        if command and command[0] == "python3":
            command[0] = sys.executable
        LOGGER.info("stage=%s command=%s", name, " ".join(command))
        subprocess.run(command, cwd=REPOSITORY_ROOT, check=True)
    missing = [str(path) for path in outputs if not path.exists()]
    if missing:
        raise RuntimeError(
            f"Stage {name} did not create outputs: {missing}"
        )
    return {
        "name": name,
        "status": "completed",
        "heavy": bool(stage.get("heavy", False)),
        "elapsed_seconds": time.perf_counter() - started,
    }


def artifact_is_valid(path: Path) -> bool:
    if not path.exists() or (path.is_file() and path.stat().st_size == 0):
        return False
    if path.is_dir():
        return any(path.iterdir())
    if path.suffix == ".json":
        try:
            json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            return False
    return True


def load_json(path: str | Path) -> dict[str, Any]:
    source = Path(path)
    if not source.exists():
        return {}
    return json.loads(source.read_text(encoding="utf-8"))


def write_report(
    path: Path,
    stages: list[dict[str, Any]],
    elapsed_seconds: float,
) -> None:
    final = load_json("artifacts/final/metrics.json")
    compliance = load_json(
        "artifacts/model_compliance/qwen_embedding.json"
    )
    corpus = load_json("artifacts/corpus/corpus_stats.json")
    candidates = load_json("artifacts/candidates/metrics.json")
    manifest = load_json("artifacts/ensemble/training_manifest.json")
    lines = [
        "# Reproducible pipeline report",
        "",
        "## Result",
        "",
        f"- OOF MAP@10: `{final.get('final_oof', {}).get('map_at_10', 'n/a')}`",
        f"- OOF Recall@10: `{final.get('final_oof', {}).get('recall_at_10', 'n/a')}`",
        f"- Submission valid: `{final.get('validation', {}).get('valid', False)}`",
        f"- SHA-256: `{final.get('sha256', 'n/a')}`",
        "",
        "## Architecture",
        "",
        "HTML-aware chunks → BM25+ + char TF-IDF + local Qwen dense "
        "retrieval → train-fold-only centroid/kNN/label propagation "
        "features → CatBoostRanker → 5 folds × 3 seeds → fixed "
        "random/grouped rank blend.",
        "",
        f"- Articles: `{corpus.get('article_count', 'n/a')}`",
        f"- Chunks: `{corpus.get('chunk_count', 'n/a')}`",
        f"- Candidate Recall@100 (random/grouped): "
        f"`{candidates.get('random', {}).get('candidate_recall_at_100', 'n/a')}` / "
        f"`{candidates.get('grouped', {}).get('candidate_recall_at_100', 'n/a')}`",
        f"- Models: `{manifest.get('final_model_count', 'n/a')}` random + "
        f"`{manifest.get('grouped_diagnostic_model_count', 'n/a')}` grouped",
        "",
        "## Local model compliance",
        "",
        f"- Model: `{compliance.get('model_name', 'n/a')}`",
        f"- Parameters: `{compliance.get('parameter_count', 'n/a')}`",
        f"- Compliant: `{compliance.get('compliant', False)}`",
        f"- External API used: `{compliance.get('external_api_used', False)}`",
        "",
        "## Stages",
        "",
        "| Stage | Status | Seconds |",
        "|---|---|---:|",
    ]
    lines.extend(
        f"| {row['name']} | {row['status']} | "
        f"{row['elapsed_seconds']:.2f} |"
        for row in stages
    )
    lines.extend(
        [
            "",
            f"Orchestration time: `{elapsed_seconds:.2f}` seconds.",
            "",
            "```bash",
            "python3 scripts/run_full_pipeline.py \\",
            "  --config configs/pipeline_max_quality.yaml",
            "```",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())

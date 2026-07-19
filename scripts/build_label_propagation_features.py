from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy import sparse
import yaml

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from src.retrieval.dense_score_aggregation import rank_rows
from src.retrieval.evaluation import QueryRecord, load_queries
from src.supervised.feature_io import write_query_article_features
from src.supervised.label_propagation import (
    LabelPropagationConfig,
    MultiLabelPropagation,
    propagation_confidence_features,
)
from src.supervised.pipeline_utils import (
    label_matrix,
    load_article_ids,
    load_fold_ids,
    transductive_similarity_matrices,
)
from src.supervised.query_graph import (
    combine_similarities,
    graph_neighbors,
    top_k_sparse_graph,
)


@dataclass(frozen=True, slots=True)
class GraphExperiment:
    name: str
    graph_space: str
    space_weights: dict[str, float]
    k: int
    min_similarity: float
    mutual: bool
    alpha: float


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build sparse transductive label-propagation features."
    )
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    config: dict[str, Any] = yaml.safe_load(
        args.config.read_text(encoding="utf-8")
    )
    output_dir = Path(config["output_dir"])
    graph_dir = output_dir / "graphs"
    output_dir.mkdir(parents=True, exist_ok=True)
    graph_dir.mkdir(parents=True, exist_ok=True)
    calibration = load_queries(config["calibration_path"])
    test = load_queries(config["test_path"])
    article_ids = load_article_ids(config["article_metadata_path"])
    qwen_calibration = np.load(
        config["qwen_calibration_embeddings"], mmap_mode="r"
    )
    qwen_test = np.load(config["qwen_test_embeddings"], mmap_mode="r")
    calibration_similarities, _ = transductive_similarity_matrices(
        calibration,
        np.asarray(qwen_calibration, dtype=np.float32),
        config["representations"],
    )
    experiments = propagation_experiments(config)
    feature_experiment = parse_feature_experiment(config)
    score_arrays: dict[str, np.ndarray] = {}
    leakage: dict[str, Any] = {"schemes": {}}
    explanation_rows: list[dict[str, Any]] = []

    for scheme, fold_column in (
        ("random", "random_fold"),
        ("grouped", "grouped_fold"),
    ):
        fold_ids = load_fold_ids(
            config["folds_path"], calibration, fold_column
        )
        features = empty_propagation_features(
            len(calibration), len(article_ids)
        )
        graph_cache: dict[
            tuple[str, int, float, bool], sparse.csr_matrix
        ] = {}
        scheme_report: list[dict[str, Any]] = []
        for fold in sorted(set(fold_ids.tolist())):
            validation = np.flatnonzero(fold_ids == fold)
            labeled_mask = fold_ids != fold
            labels = label_matrix(
                calibration, article_ids, labeled_mask
            )
            if np.count_nonzero(labels[validation]) != 0:
                raise AssertionError(
                    f"Validation labels present in {scheme} fold {fold}"
                )
            selected_batches: dict[str, np.ndarray] = {}
            selected_result_metadata: dict[str, tuple[int, bool]] = {}
            for experiment in experiments:
                graph = cached_graph(
                    graph_cache,
                    calibration_similarities,
                    experiment,
                    config,
                )
                result = propagate(graph, labels, labeled_mask, experiment, config)
                score_arrays.setdefault(
                    f"{scheme}__{experiment.name}",
                    np.zeros(
                        (len(calibration), len(article_ids)),
                        dtype=np.float32,
                    ),
                )[validation] = result.scores[validation]
            for space, weights in config["graphs"]["spaces"].items():
                selected = GraphExperiment(
                    name=f"feature_{space}",
                    graph_space=space,
                    space_weights={
                        str(key): float(value)
                        for key, value in weights.items()
                    },
                    k=feature_experiment.k,
                    min_similarity=feature_experiment.min_similarity,
                    mutual=feature_experiment.mutual,
                    alpha=feature_experiment.alpha,
                )
                graph = cached_graph(
                    graph_cache,
                    calibration_similarities,
                    selected,
                    config,
                )
                result = propagate(
                    graph, labels, labeled_mask, selected, config
                )
                selected_batches[space] = result.scores[validation]
                selected_result_metadata[space] = (
                    result.iterations,
                    result.converged,
                )
                if space == feature_experiment.graph_space:
                    assign_propagation_features(
                        features,
                        validation,
                        result.scores[validation],
                        labels,
                        calibration_similarities,
                        selected.space_weights,
                        result.iterations,
                        result.converged,
                    )
                    explanation_rows.extend(
                        neighbor_explanations(
                            scheme,
                            fold,
                            calibration,
                            graph,
                            validation,
                            labeled_mask,
                            result.scores,
                            article_ids,
                        )
                    )
            for space, values in selected_batches.items():
                features[f"lp_{space}_score"][validation] = values
            scheme_report.append(
                {
                    "fold": int(fold),
                    "training_query_count": int(np.count_nonzero(labeled_mask)),
                    "validation_query_count": len(validation),
                    "validation_initial_label_nnz": 0,
                    "test_nodes_in_graph": 0,
                    "feature_iterations": selected_result_metadata[
                        feature_experiment.graph_space
                    ][0],
                    "feature_converged": selected_result_metadata[
                        feature_experiment.graph_space
                    ][1],
                }
            )
        selected_graph = cached_graph(
            graph_cache,
            calibration_similarities,
            feature_experiment,
            config,
        )
        sparse.save_npz(
            graph_dir / f"{scheme}_calibration_selected.npz",
            selected_graph,
            compressed=True,
        )
        write_query_article_features(
            str(
                output_dir
                / (
                    "calibration_oof.parquet"
                    if scheme == "random"
                    else "calibration_grouped_oof.parquet"
                )
            ),
            calibration,
            article_ids,
            features,
            fold_ids=fold_ids,
        )
        leakage["schemes"][scheme] = scheme_report

    combined_records = [
        *calibration,
        *[
            QueryRecord(
                query_id=record.query_id,
                query_text=record.query_text,
                ground_truth=(),
            )
            for record in test
        ],
    ]
    combined_qwen = np.vstack(
        [
            np.asarray(qwen_calibration, dtype=np.float32),
            np.asarray(qwen_test, dtype=np.float32),
        ]
    )
    test_similarities, _ = transductive_similarity_matrices(
        combined_records,
        combined_qwen,
        config["representations"],
    )
    labeled_mask = np.zeros(len(combined_records), dtype=np.bool_)
    labeled_mask[: len(calibration)] = True
    labels = label_matrix(combined_records, article_ids, labeled_mask)
    if np.count_nonzero(labels[len(calibration) :]) != 0:
        raise AssertionError("Test nodes must have zero initial labels")
    test_graph_cache: dict[
        tuple[str, int, float, bool], sparse.csr_matrix
    ] = {}
    for experiment in experiments:
        graph = cached_graph(
            test_graph_cache, test_similarities, experiment, config
        )
        result = propagate(
            graph, labels, labeled_mask, experiment, config
        )
        score_arrays[f"test__{experiment.name}"] = result.scores[
            len(calibration) :
        ]
    test_features = empty_propagation_features(
        len(test), len(article_ids)
    )
    selected_test_results: dict[str, np.ndarray] = {}
    for space, weights in config["graphs"]["spaces"].items():
        selected = GraphExperiment(
            name=f"feature_{space}",
            graph_space=space,
            space_weights={
                str(key): float(value) for key, value in weights.items()
            },
            k=feature_experiment.k,
            min_similarity=feature_experiment.min_similarity,
            mutual=feature_experiment.mutual,
            alpha=feature_experiment.alpha,
        )
        graph = cached_graph(
            test_graph_cache, test_similarities, selected, config
        )
        result = propagate(graph, labels, labeled_mask, selected, config)
        selected_test_results[space] = result.scores[len(calibration) :]
        if space == feature_experiment.graph_space:
            assign_propagation_features(
                test_features,
                np.arange(len(test)),
                result.scores[len(calibration) :],
                labels,
                test_similarities,
                selected.space_weights,
                result.iterations,
                result.converged,
                target_offset=len(calibration),
            )
            explanation_rows.extend(
                neighbor_explanations(
                    "test",
                    -1,
                    combined_records,
                    graph,
                    np.arange(
                        len(calibration), len(combined_records)
                    ),
                    labeled_mask,
                    result.scores,
                    article_ids,
                )
            )
            sparse.save_npz(
                graph_dir / "test_selected.npz",
                graph,
                compressed=True,
            )
    for space, values in selected_test_results.items():
        test_features[f"lp_{space}_score"] = values
    write_query_article_features(
        str(output_dir / "test.parquet"),
        test,
        article_ids,
        test_features,
    )
    np.savez_compressed(output_dir / "experiment_scores.npz", **score_arrays)
    with (output_dir / "neighbor_context.jsonl").open(
        "w", encoding="utf-8"
    ) as stream:
        for row in explanation_rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    leakage["test"] = {
        "calibration_labeled_nodes": len(calibration),
        "test_unlabeled_nodes": len(test),
        "test_initial_label_nnz": 0,
        "calibration_cv_contains_test_nodes": False,
    }
    leakage["passed"] = True
    leakage["statement"] = (
        "Validation/test nodes have zero initial labels. Calibration CV graphs "
        "contain no test nodes; final test graphs label only calibration nodes."
    )
    (output_dir / "leakage_report.json").write_text(
        json.dumps(leakage, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    manifest = {
        "experiments": sorted(score_arrays),
        "calibration_nodes": len(calibration),
        "test_nodes": len(test),
        "article_count": len(article_ids),
        "leakage_check_passed": True,
        "sparse_graphs": True,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


def propagation_experiments(
    config: dict[str, Any],
) -> list[GraphExperiment]:
    default = parse_feature_experiment(config)
    values: dict[str, GraphExperiment] = {}

    def add(
        name: str,
        *,
        space: str = default.graph_space,
        k: int = default.k,
        threshold: float = default.min_similarity,
        mutual: bool = default.mutual,
        alpha: float = default.alpha,
    ) -> None:
        values[name] = GraphExperiment(
            name=name,
            graph_space=space,
            space_weights={
                str(key): float(value)
                for key, value in config["graphs"]["spaces"][space].items()
            },
            k=k,
            min_similarity=threshold,
            mutual=mutual,
            alpha=alpha,
        )

    for space in config["graphs"]["spaces"]:
        add(f"{space}_k{default.k}_a{default.alpha}", space=space)
    for k in config["graphs"]["k_values"]:
        add(f"combined_k{k}_a{default.alpha}", k=int(k))
    for threshold in config["graphs"]["min_similarity"]:
        add(
            f"combined_k{default.k}_t{threshold}_a{default.alpha}",
            threshold=float(threshold),
        )
    for mutual in config["graphs"]["mutual"]:
        add(
            f"combined_k{default.k}_mutual{int(bool(mutual))}_a{default.alpha}",
            mutual=bool(mutual),
        )
    for alpha in config["propagation"]["alpha"]:
        add(
            f"combined_k{default.k}_a{alpha}",
            alpha=float(alpha),
        )
    return list(values.values())


def parse_feature_experiment(config: dict[str, Any]) -> GraphExperiment:
    raw = config["feature_config"]
    space = str(raw["graph_space"])
    return GraphExperiment(
        name="feature",
        graph_space=space,
        space_weights={
            str(key): float(value)
            for key, value in config["graphs"]["spaces"][space].items()
        },
        k=int(raw["k"]),
        min_similarity=float(raw["min_similarity"]),
        mutual=bool(raw["mutual"]),
        alpha=float(raw["alpha"]),
    )


def cached_graph(
    cache: dict[tuple[str, int, float, bool], sparse.csr_matrix],
    similarities: dict[str, np.ndarray],
    experiment: GraphExperiment,
    config: dict[str, Any],
) -> sparse.csr_matrix:
    key = (
        experiment.graph_space,
        experiment.k,
        experiment.min_similarity,
        experiment.mutual,
    )
    if key not in cache:
        combined = combine_similarities(
            similarities, experiment.space_weights
        )
        cache[key] = top_k_sparse_graph(
            combined,
            k=experiment.k,
            min_similarity=experiment.min_similarity,
            mutual=experiment.mutual,
            self_loop_weight=float(
                config["graphs"]["self_loop_weight"]
            ),
        )
    return cache[key]


def propagate(
    graph: sparse.csr_matrix,
    labels: np.ndarray,
    labeled_mask: np.ndarray,
    experiment: GraphExperiment,
    config: dict[str, Any],
) -> Any:
    return MultiLabelPropagation(
        LabelPropagationConfig(
            name=experiment.name,
            alpha=experiment.alpha,
            max_iterations=int(
                config["propagation"]["max_iterations"]
            ),
            tolerance=float(config["propagation"]["tolerance"]),
            clamp_mode=str(config["propagation"]["clamp_mode"]),
            clamp_strength=float(
                config["propagation"]["clamp_strength"]
            ),
        )
    ).fit_predict(graph, labels, labeled_mask)


def empty_propagation_features(
    query_count: int,
    article_count: int,
) -> dict[str, np.ndarray]:
    values = {
        name: np.zeros(
            (query_count, article_count),
            dtype=(
                np.int32
                if name in {"lp_rank", "lp_iterations"}
                else np.bool_
                if name in {"lp_known_article", "lp_converged"}
                else np.float32
            ),
        )
        for name in (
            "lp_article_score",
            "lp_qwen_score",
            "lp_char_score",
            "lp_word_score",
            "lp_combined_score",
            "lp_rank",
            "lp_confidence",
            "lp_entropy",
            "lp_margin",
            "lp_global_nearest_similarity",
            "lp_iterations",
            "lp_converged",
            "lp_known_article",
        )
    }
    return values


def assign_propagation_features(
    target: dict[str, np.ndarray],
    target_indices: np.ndarray,
    scores: np.ndarray,
    labels: np.ndarray,
    similarities: dict[str, np.ndarray],
    space_weights: dict[str, float],
    iterations: int,
    converged: bool,
    *,
    target_offset: int = 0,
) -> None:
    confidence = propagation_confidence_features(scores)
    target["lp_article_score"][target_indices] = scores
    target["lp_combined_score"][target_indices] = scores
    target["lp_rank"][target_indices] = rank_rows(scores)
    for name, values in confidence.items():
        target[f"lp_{name}"][target_indices] = np.broadcast_to(
            values[:, None], scores.shape
        )
    combined_similarity = combine_similarities(
        similarities, space_weights
    )
    rows = target_offset + np.arange(len(target_indices))
    local = combined_similarity[rows].copy()
    local[np.arange(len(rows)), rows] = -np.inf
    nearest = np.max(local, axis=1)
    target["lp_global_nearest_similarity"][
        target_indices
    ] = np.broadcast_to(nearest[:, None], scores.shape)
    target["lp_iterations"][target_indices] = iterations
    target["lp_converged"][target_indices] = converged
    known = np.any(labels > 0, axis=0)
    target["lp_known_article"][target_indices] = np.broadcast_to(
        known[None, :], scores.shape
    )


def neighbor_explanations(
    scheme: str,
    fold: int,
    records: Sequence[QueryRecord],
    graph: sparse.csr_matrix,
    target_indices: np.ndarray,
    labeled_mask: np.ndarray,
    propagated_scores: np.ndarray,
    article_ids: Sequence[str],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for target in target_indices:
        neighbors, weights = graph_neighbors(graph, int(target))
        context: list[dict[str, Any]] = []
        for neighbor, weight in zip(neighbors, weights, strict=True):
            if int(neighbor) == int(target):
                continue
            is_labeled = bool(labeled_mask[int(neighbor)])
            context.append(
                {
                    "query_id": records[int(neighbor)].query_id,
                    "query_text": records[int(neighbor)].query_text,
                    "similarity": float(weight),
                    "labeled": is_labeled,
                    "labels": (
                        list(records[int(neighbor)].ground_truth)
                        if is_labeled
                        else []
                    ),
                }
            )
            if len(context) == 5:
                break
        order = np.argsort(
            -propagated_scores[int(target)], kind="stable"
        )[:10]
        rows.append(
            {
                "scheme": scheme,
                "fold": fold,
                "query_id": records[int(target)].query_id,
                "query_text": records[int(target)].query_text,
                "neighbors": context,
                "propagated_top_articles": [
                    {
                        "article_id": str(article_ids[int(position)]),
                        "score": float(
                            propagated_scores[int(target), position]
                        ),
                    }
                    for position in order
                ],
            }
        )
    return rows


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse

from src.supervised.query_graph import row_normalize_graph


@dataclass(frozen=True, slots=True)
class LabelPropagationConfig:
    name: str
    alpha: float
    max_iterations: int
    tolerance: float
    clamp_mode: str
    clamp_strength: float


@dataclass(slots=True)
class LabelPropagationResult:
    scores: np.ndarray
    iterations: int
    converged: bool
    max_delta: float


class MultiLabelPropagation:
    """Sparse multi-label propagation with optional hard/partial clamping."""

    def __init__(self, config: LabelPropagationConfig) -> None:
        if not 0 <= config.alpha < 1:
            raise ValueError("alpha must be in [0, 1)")
        self.config = config

    def fit_predict(
        self,
        graph: sparse.csr_matrix,
        initial_labels: np.ndarray,
        labeled_mask: np.ndarray,
    ) -> LabelPropagationResult:
        if graph.shape[0] != initial_labels.shape[0]:
            raise ValueError("Graph and label matrix row counts differ")
        if labeled_mask.shape != (graph.shape[0],):
            raise ValueError("Labeled mask has wrong shape")
        transition = row_normalize_graph(graph)
        labels = np.asarray(initial_labels, dtype=np.float32)
        scores = labels.copy()
        max_delta = float("inf")
        for iteration in range(1, self.config.max_iterations + 1):
            next_scores = (
                np.float32(self.config.alpha) * (transition @ scores)
                + np.float32(1.0 - self.config.alpha) * labels
            )
            if self.config.clamp_mode == "hard":
                next_scores[labeled_mask] = labels[labeled_mask]
            elif self.config.clamp_mode == "partial":
                strength = np.float32(self.config.clamp_strength)
                next_scores[labeled_mask] = (
                    strength * labels[labeled_mask]
                    + (1.0 - strength) * next_scores[labeled_mask]
                )
            elif self.config.clamp_mode != "none":
                raise ValueError(
                    f"Unknown clamp mode: {self.config.clamp_mode}"
                )
            max_delta = float(np.max(np.abs(next_scores - scores)))
            scores = np.asarray(next_scores, dtype=np.float32)
            if max_delta <= self.config.tolerance:
                return LabelPropagationResult(
                    scores=scores,
                    iterations=iteration,
                    converged=True,
                    max_delta=max_delta,
                )
        return LabelPropagationResult(
            scores=scores,
            iterations=self.config.max_iterations,
            converged=False,
            max_delta=max_delta,
        )


def propagation_confidence_features(
    article_scores: np.ndarray,
) -> dict[str, np.ndarray]:
    clipped = np.maximum(article_scores, 0.0)
    total = np.sum(clipped, axis=1, keepdims=True)
    probabilities = np.divide(
        clipped,
        total,
        out=np.zeros_like(clipped, dtype=np.float32),
        where=total > 0,
    )
    safe = np.where(probabilities > 0, probabilities, 1.0)
    entropy = -np.sum(probabilities * np.log(safe), axis=1)
    denominator = np.log(max(2, article_scores.shape[1]))
    entropy = entropy / denominator
    sorted_scores = np.sort(article_scores, axis=1)[:, ::-1]
    confidence = sorted_scores[:, 0]
    margin = (
        sorted_scores[:, 0] - sorted_scores[:, 1]
        if article_scores.shape[1] > 1
        else sorted_scores[:, 0]
    )
    return {
        "confidence": confidence.astype(np.float32),
        "entropy": entropy.astype(np.float32),
        "margin": margin.astype(np.float32),
    }

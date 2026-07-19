from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupKFold

from src.retrieval.evaluation import QueryRecord


@dataclass(frozen=True, slots=True)
class FoldAssignment:
    query_id: int
    random_fold: int
    grouped_fold: int
    group_id: int


def build_fold_assignments(
    records: Sequence[QueryRecord],
    *,
    folds: int,
    random_state: int,
    group_clusters: int,
) -> tuple[list[FoldAssignment], dict[str, str]]:
    random_folds, random_method = iterative_multilabel_folds(
        records,
        folds=folds,
        random_state=random_state,
    )
    grouped_folds, groups = grouped_query_folds(
        records,
        folds=folds,
        random_state=random_state,
        group_clusters=group_clusters,
    )
    assignments = [
        FoldAssignment(
            query_id=record.query_id,
            random_fold=int(random_folds[index]),
            grouped_fold=int(grouped_folds[index]),
            group_id=int(groups[index]),
        )
        for index, record in enumerate(records)
    ]
    return assignments, {
        "random_method": random_method,
        "grouped_method": "char_tfidf_minibatch_kmeans_groupkfold",
    }


def iterative_multilabel_folds(
    records: Sequence[QueryRecord],
    *,
    folds: int,
    random_state: int,
) -> tuple[np.ndarray, str]:
    try:
        from iterstrat.ml_stratifiers import MultilabelStratifiedKFold

        labels = sorted(
            {label for record in records for label in record.ground_truth}
        )
        label_index = {label: index for index, label in enumerate(labels)}
        y = np.zeros((len(records), len(labels)), dtype=np.int8)
        for row, record in enumerate(records):
            for label in record.ground_truth:
                y[row, label_index[label]] = 1
        result = np.empty(len(records), dtype=np.int16)
        splitter = MultilabelStratifiedKFold(
            n_splits=folds,
            shuffle=True,
            random_state=random_state,
        )
        for fold, (_, validation) in enumerate(
            splitter.split(np.zeros(len(records)), y)
        ):
            result[validation] = fold
        return result, "iterative_multilabel_stratified"
    except ImportError:
        return (
            deterministic_multilabel_fallback(records, folds=folds),
            "deterministic_multilabel_greedy_fallback",
        )


def deterministic_multilabel_fallback(
    records: Sequence[QueryRecord],
    *,
    folds: int,
) -> np.ndarray:
    label_totals = Counter(
        label for record in records for label in record.ground_truth
    )
    target_size = len(records) / folds
    target_label = {
        label: count / folds for label, count in label_totals.items()
    }
    ordered = sorted(
        range(len(records)),
        key=lambda index: (
            min(
                (
                    label_totals[label]
                    for label in records[index].ground_truth
                ),
                default=0,
            ),
            -len(records[index].ground_truth),
            records[index].query_id,
        ),
    )
    fold_sizes = np.zeros(folds, dtype=np.int32)
    fold_labels: list[defaultdict[str, int]] = [
        defaultdict(int) for _ in range(folds)
    ]
    assignments = np.empty(len(records), dtype=np.int16)
    for index in ordered:
        labels = records[index].ground_truth
        fold = min(
            range(folds),
            key=lambda candidate: (
                sum(
                    (
                        fold_labels[candidate][label] + 1
                    )
                    / max(target_label[label], 1e-6)
                    for label in labels
                ),
                fold_sizes[candidate] / max(target_size, 1e-6),
                candidate,
            ),
        )
        assignments[index] = fold
        fold_sizes[fold] += 1
        for label in labels:
            fold_labels[fold][label] += 1
    return assignments


def grouped_query_folds(
    records: Sequence[QueryRecord],
    *,
    folds: int,
    random_state: int,
    group_clusters: int,
) -> tuple[np.ndarray, np.ndarray]:
    texts = [record.query_text for record in records]
    vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=1,
        max_features=30000,
        lowercase=True,
        sublinear_tf=True,
        dtype=np.float32,
    )
    matrix = vectorizer.fit_transform(texts)
    cluster_count = min(group_clusters, max(folds, len(records) // 3))
    groups = MiniBatchKMeans(
        n_clusters=cluster_count,
        random_state=random_state,
        n_init=5,
        batch_size=256,
    ).fit_predict(matrix)
    fold_ids = np.empty(len(records), dtype=np.int16)
    splitter = GroupKFold(n_splits=folds)
    dummy = np.zeros(len(records), dtype=np.int8)
    for fold, (_, validation) in enumerate(
        splitter.split(dummy, groups=groups)
    ):
        fold_ids[validation] = fold
    return fold_ids, np.asarray(groups, dtype=np.int32)


def assert_no_fold_overlap(
    fold_ids: np.ndarray,
    folds: int,
) -> None:
    all_indices = set(range(len(fold_ids)))
    for fold in range(folds):
        validation = set(np.flatnonzero(fold_ids == fold).tolist())
        training = all_indices - validation
        if training & validation:
            raise AssertionError(f"Leakage in fold {fold}")
        if not validation:
            raise AssertionError(f"Fold {fold} is empty")

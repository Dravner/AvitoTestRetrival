from __future__ import annotations

import random

import numpy as np
import pandas as pd

from scripts.train_ensemble import (
    set_global_seed,
    training_dataset_hash,
)


def test_global_seed_reproduces_python_and_numpy() -> None:
    set_global_seed(52)
    first = (random.random(), np.random.random(3))
    set_global_seed(52)
    second = (random.random(), np.random.random(3))

    assert first[0] == second[0]
    assert np.array_equal(first[1], second[1])


def test_training_dataset_hash_is_stable() -> None:
    frame = pd.DataFrame(
        {
            "query_id": [1, 2],
            "article_id": ["a", "b"],
            "label": [1, 0],
            "fold_id": [0, 1],
            "feature": [0.1, 0.2],
        }
    )

    first = training_dataset_hash(frame, ["feature"])
    second = training_dataset_hash(frame.copy(), ["feature"])

    assert first == second


def test_training_dataset_hash_changes_with_data() -> None:
    frame = pd.DataFrame(
        {
            "query_id": [1],
            "article_id": ["a"],
            "label": [1],
            "fold_id": [0],
            "feature": [0.1],
        }
    )
    changed = frame.copy()
    changed.loc[0, "feature"] = 0.2

    assert training_dataset_hash(
        frame, ["feature"]
    ) != training_dataset_hash(changed, ["feature"])


import numpy as np

from src.supervised.query_prototypes import (
    ArticlePrototypeModel,
    PrototypeConfig,
)
from src.validation.folds import assert_no_fold_overlap


def test_validation_query_is_not_in_centroid_training_ids() -> None:
    query_ids = np.asarray([10, 11, 12, 13])
    folds = np.asarray([0, 1, 0, 1])
    validation = np.flatnonzero(folds == 0)
    training = np.flatnonzero(folds != 0)
    model = ArticlePrototypeModel(
        ["a"],
        PrototypeConfig(
            name="single",
            multiple=False,
            weighting="none",
            aggregation="max",
        ),
    ).fit(
        np.eye(2, dtype=np.float32),
        [("a",), ("a",)],
        query_ids=query_ids[training],
    )

    assert not set(query_ids[validation]) & set(model.training_query_ids)


def test_fold_partitions_do_not_overlap() -> None:
    assert_no_fold_overlap(np.asarray([0, 1, 2, 0, 1, 2]), folds=3)

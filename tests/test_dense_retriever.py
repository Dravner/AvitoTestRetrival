import numpy as np
import pytest
import torch

from src.embeddings.local_qwen_embedder import LocalDenseEmbedder
from src.retrieval.dense_retriever import DenseRetriever


def test_last_token_pool_and_normalized_embeddings() -> None:
    states = torch.tensor(
        [
            [[1.0, 0.0], [0.0, 2.0], [3.0, 0.0]],
            [[0.0, 1.0], [4.0, 0.0], [0.0, 0.0]],
        ]
    )
    mask = torch.tensor([[1, 1, 1], [1, 1, 0]])
    pooled = LocalDenseEmbedder.last_token_pool(states, mask)
    normalized = torch.nn.functional.normalize(pooled, p=2, dim=1)

    assert torch.equal(pooled, torch.tensor([[3.0, 0.0], [4.0, 0.0]]))
    assert torch.allclose(torch.linalg.vector_norm(normalized, dim=1), torch.ones(2))


def test_dense_search_and_chunk_features() -> None:
    retriever = DenseRetriever(
        title_embeddings=np.array([[1, 0], [0, 1]], dtype=np.float32),
        fulltext_embeddings=np.array([[1, 0], [0, 1]], dtype=np.float32),
        chunk_embeddings=np.array(
            [[1, 0], [0.8, 0.2], [0, 1]],
            dtype=np.float32,
        ),
        article_ids=["1", "2"],
        chunk_ids=["1_0000", "1_0001", "2_0000"],
        chunk_article_indices=np.array([0, 0, 1]),
        aggregation_weights={"qwen_chunk_max": 1.0},
        chunk_score_threshold=0.5,
    )

    results = retriever.search(np.array([1, 0], dtype=np.float32), top_k=2)

    assert results[0].article_id == "1"
    assert results[0].best_chunk_ids[0] == "1_0000"
    assert results[0].feature_values["qwen_chunk_second"] == pytest.approx(0.8)
    assert results[0].feature_values["qwen_chunk_count_above_threshold"] == 2


def test_embedding_metadata_shape_mismatch_is_rejected() -> None:
    with pytest.raises(ValueError, match="Title embedding rows"):
        DenseRetriever(
            title_embeddings=np.ones((1, 2), dtype=np.float32),
            fulltext_embeddings=np.ones((2, 2), dtype=np.float32),
            chunk_embeddings=np.ones((2, 2), dtype=np.float32),
            article_ids=["1", "2"],
            chunk_ids=["1_0000", "2_0000"],
            chunk_article_indices=np.array([0, 1]),
        )


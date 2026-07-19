import numpy as np
import pytest

from src.embeddings.embedding_cache import (
    CacheIdentity,
    EmbeddingCache,
    EmbeddingCacheError,
)


def identity(model_name: str = "model-a") -> CacheIdentity:
    return CacheIdentity(
        model_name=model_name,
        model_revision="revision",
        embedding_dimension=4,
        normalize_embeddings=True,
        max_length=32,
        text_hash=EmbeddingCache.hash_texts(["один", "два"]),
        row_count=2,
        instruction=None,
    )


def test_cache_resumes_and_preserves_shape(tmp_path) -> None:
    cache = EmbeddingCache(tmp_path / "embeddings.npy")
    array, next_index = cache.open_or_create(
        identity=identity(),
        output_dtype=np.dtype("float32"),
        resume=True,
    )
    array[0] = [1, 0, 0, 0]
    array.flush()
    cache.mark_progress(identity(), np.dtype("float32"), next_index=1)

    resumed, next_index = cache.open_or_create(
        identity=identity(),
        output_dtype=np.dtype("float32"),
        resume=True,
    )

    assert resumed.shape == (2, 4)
    assert next_index == 1
    assert np.array_equal(resumed[0], [1, 0, 0, 0])


def test_cache_from_another_model_is_rejected(tmp_path) -> None:
    cache = EmbeddingCache(tmp_path / "embeddings.npy")
    cache.open_or_create(
        identity=identity("model-a"),
        output_dtype=np.dtype("float32"),
        resume=True,
    )

    with pytest.raises(EmbeddingCacheError, match="model_name"):
        cache.open_or_create(
            identity=identity("model-b"),
            output_dtype=np.dtype("float32"),
            resume=True,
        )


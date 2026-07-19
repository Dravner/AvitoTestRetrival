from pathlib import Path

import pytest

from src.compliance.network_guard import NetworkAccessBlocked, block_network


def test_offline_guard_blocks_socket_connections() -> None:
    import socket

    with block_network(), pytest.raises(NetworkAccessBlocked):
        socket.create_connection(("example.com", 443))


def test_inference_module_has_no_remote_embedding_client() -> None:
    source = Path("src/embeddings/local_qwen_embedder.py").read_text(
        encoding="utf-8"
    )
    forbidden = (
        "InferenceClient",
        "OpenAI(",
        "Cohere",
        "Voyage",
        "Gemini",
        "requests.post",
        "httpx.",
        "aiohttp",
    )

    assert all(marker not in source for marker in forbidden)


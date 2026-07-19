from __future__ import annotations

import socket
from contextlib import contextmanager
from typing import Iterator


class NetworkAccessBlocked(RuntimeError):
    """Raised when code attempts network access inside an offline section."""


@contextmanager
def block_network() -> Iterator[None]:
    """Block socket connections while local model inference is running."""

    original_connect = socket.socket.connect
    original_connect_ex = socket.socket.connect_ex
    original_create_connection = socket.create_connection

    def blocked_connect(*args: object, **kwargs: object) -> None:
        raise NetworkAccessBlocked(
            "Network access is disabled during local model inference."
        )

    socket.socket.connect = blocked_connect  # type: ignore[method-assign]
    socket.socket.connect_ex = blocked_connect  # type: ignore[method-assign]
    socket.create_connection = blocked_connect  # type: ignore[assignment]
    try:
        yield
    finally:
        socket.socket.connect = original_connect  # type: ignore[method-assign]
        socket.socket.connect_ex = original_connect_ex  # type: ignore[method-assign]
        socket.create_connection = original_create_connection  # type: ignore[assignment]

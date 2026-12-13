"""Phase 8: raw websocket handshakes against the chat UI, for the hostile-``Origin`` probes.

Only the status code of the handshake is read (101 accepted, anything else refused); nothing is
sent after it. Used by the integration test (``make ui`` under ``strace``) and by the Docker
tests (the UI container's published port).
"""

from __future__ import annotations

import base64
import os
import socket
from typing import Final

STREAM_PATH: Final = "/_stcore/stream"
FOREIGN: Final = "rebind.example"


def handshake(port: int, *, host: str, origin: str, timeout: float = 10.0) -> int:
    """Open ``ws://127.0.0.1:<port>/_stcore/stream`` with these headers; the HTTP status."""
    key = base64.b64encode(os.urandom(16)).decode("ascii")
    request = (
        f"GET {STREAM_PATH} HTTP/1.1\r\n"
        f"Host: {host}\r\n"
        "Upgrade: websocket\r\n"
        "Connection: Upgrade\r\n"
        f"Sec-WebSocket-Key: {key}\r\n"
        "Sec-WebSocket-Version: 13\r\n"
        f"Origin: {origin}\r\n"
        "\r\n"
    )
    with socket.create_connection(("127.0.0.1", port), timeout=timeout) as connection:
        connection.sendall(request.encode("ascii"))
        status_line = connection.recv(1024).split(b"\r\n", 1)[0]
    return int(status_line.split()[1])


def probes(port: int) -> dict[str, int]:
    """The three handshakes: the UI's own origin (the control), a foreign ``Origin``, and a
    foreign ``Origin`` equal to a foreign ``Host`` (what a DNS-rebinding page sends)."""
    own = f"127.0.0.1:{port}"
    foreign = f"{FOREIGN}:{port}"
    return {
        "own_origin": handshake(port, host=own, origin=f"http://{own}"),
        "foreign_origin": handshake(port, host=own, origin=f"http://{foreign}"),
        "rebinding": handshake(port, host=foreign, origin=f"http://{foreign}"),
    }

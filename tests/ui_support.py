"""Helpers for the Phase 6 UI tests: canned API payloads and an httpx.MockTransport API.

Not a test module (pytest does not collect it).
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from typing import Any

import httpx

INFO: dict[str, Any] = {
    "max_question_chars": 2000,
    "modes": ["explain", "code"],
    "languages": ["markdown", "python"],
    "deadlines": {
        "explain": {"first_token_s": 360.0, "total_s": 600.0},
        "code": {"first_token_s": 480.0, "total_s": 900.0},
    },
    "model": "fake-llm",
    "model_digest": None,
    "embedder_digest": None,
    "retrieval_mode": "vector",
    "index": {"generation": "abcd1234", "nodes": 5, "current": True},
    "queue_capacity": 2,
    "heartbeat_s": 10.0,
    "index_enabled": False,
}


def source(
    n: int = 1, *, path: str = "src/units/convert.py", symbol: str | None = "f", cited: bool = True
) -> dict[str, Any]:
    return {
        "n": n,
        "file_path": path,
        "symbol": symbol,
        "start_line": 1,
        "end_line": 3,
        "score": 0.5,
        "cited": cited,
    }


def result(
    answer: str = "It adds 273.15 [1].",
    *,
    status: str = "answered",
    warnings: Sequence[str] = (),
    complete: bool = True,
    mode: str = "explain",
    sources: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "answer": answer,
        "sources": list(sources) if sources is not None else [source()],
        "status": status,
        "warnings": list(warnings),
        "is_complete": complete,
        "mode": mode,
        "retrieval_mode": "vector",
        "model_digest": None,
        "omitted": 0,
    }


def ndjson(*events: dict[str, Any]) -> bytes:
    return b"".join(json.dumps(e).encode() + b"\n" for e in events)


def answered(text: str = "It adds 273.15 [1].", **kwargs: Any) -> bytes:
    pieces = [{"event": "token", "text": word} for word in text.split(" ")]
    return ndjson(
        {"event": "queued", "position": 0},
        {"event": "retrieving"},
        {"event": "generating"},
        *pieces,
        {"event": "final", "result": result(text, **kwargs)},
    )


Handler = Callable[[httpx.Request], httpx.Response]


def api(
    ask: bytes | Handler | None = None,
    *,
    info: dict[str, Any] | None = None,
    seen: list[httpx.Request] | None = None,
) -> httpx.MockTransport:
    """A fake API: ``GET /info`` and ``POST /ask`` (a canned NDJSON body or a handler)."""

    def handle(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(request)
        if request.url.path == "/info":
            return httpx.Response(200, json=INFO if info is None else info)
        if request.url.path == "/ask":
            if callable(ask):
                return ask(request)
            return httpx.Response(
                200,
                content=answered() if ask is None else ask,
                headers={"content-type": "application/x-ndjson"},
            )
        return httpx.Response(404, json={"code": "NOT_FOUND", "exit_code": None, "message": "x"})

    return httpx.MockTransport(handle)

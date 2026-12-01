"""Phase 5, Step 1 (B2): the streaming generation client, hermetic (httpx MockTransport).

No Ollama, no network: a mock transport plays the server, including one that goes silent
(its stream blocks until the watchdog closes it). Server-provided text carries a sentinel
that must never reach an exception message.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable, Iterator, Sequence

import httpx
import pytest

from src.errors import (
    ContextBudgetError,
    GenerationTimeoutError,
    InvalidResponseError,
    ModelNotFoundError,
    OllamaUnavailableError,
)
from src.ollama_client import (
    GENERATE_PATH,
    OllamaStreamClient,
    StreamRequest,
    StreamResult,
    TimerFactory,
)

BASE = "http://localhost:11434"
SENTINEL = "zqsentinelserver5202"
FINAL = {
    "done": True,
    "done_reason": "stop",
    "prompt_eval_count": 120,
    "prompt_eval_cached_count": 30,
    "eval_count": 2,
    "total_duration": 9_000_000,
    "load_duration": 1_000_000,
    "prompt_eval_duration": 5_000_000,
    "eval_duration": 3_000_000,
}


def _request(system: str = "rules", num_predict: int = 384) -> StreamRequest:
    return StreamRequest("code-model", system, "data and question", 16384, 42, num_predict)


def _ndjson(*objects: object) -> bytes:
    return b"".join(json.dumps(o).encode() + b"\n" for o in objects)


def _client(
    handler: Callable[[httpx.Request], httpx.Response], timer_factory: TimerFactory | None = None
) -> OllamaStreamClient:
    transport = httpx.MockTransport(handler)
    if timer_factory is None:
        return OllamaStreamClient(BASE, transport=transport)
    return OllamaStreamClient(BASE, transport=transport, timer_factory=timer_factory)


def _run(client: OllamaStreamClient, on_token: Callable[[str], None] | None = None) -> StreamResult:
    return client.generate_stream(
        _request(), first_token_timeout=5.0, total_timeout=10.0, on_token=on_token
    )


class Blocking(httpx.SyncByteStream):
    """Sends ``before``, then stays silent until closed (a server that hangs)."""

    def __init__(self, before: Sequence[bytes] = (), release: threading.Event | None = None):
        self._before = before
        self._closed = threading.Event()
        self._release = release
        self.closed = False

    def __iter__(self) -> Iterator[bytes]:
        yield from self._before
        if self._release is not None:
            while not (self._release.is_set() or self._closed.is_set()):
                self._release.wait(0.01)
            if self._release.is_set() and not self._closed.is_set():
                yield _ndjson({"response": "late"}, FINAL)
                return
        self._closed.wait(10)

    def close(self) -> None:
        self.closed = True
        self._closed.set()


class ManualTimer:
    def __init__(self, seconds: float, action: Callable[[], None]) -> None:
        self.seconds = seconds
        self.action = action
        self.started = self.cancelled = False

    def start(self) -> None:
        self.started = True

    def cancel(self) -> None:
        self.cancelled = True


def test_the_payload_is_exact_and_the_stream_is_assembled() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(
            200, content=_ndjson({"response": "Hello"}, {"response": " [1]"}, FINAL)
        )

    pieces: list[str] = []
    result = _client(handler).generate_stream(
        _request(num_predict=768),
        first_token_timeout=5.0,
        total_timeout=10.0,
        on_token=pieces.append,
    )

    (request,) = seen
    assert (request.method, request.url.path) == ("POST", GENERATE_PATH)
    assert json.loads(request.content) == {
        "model": "code-model",
        "system": "rules",
        "prompt": "data and question",
        "stream": True,
        "options": {"num_ctx": 16384, "temperature": 0, "seed": 42, "num_predict": 768},
        "truncate": False,
        "shift": False,
    }
    assert pieces == ["Hello", " [1]"]
    assert (result.text, result.done_reason) == ("Hello [1]", "stop")
    assert result.prompt_eval_cached_count == 30
    assert result.first_token_ms is not None


def test_a_length_cut_is_a_result_not_an_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, content=_ndjson({"response": "partial"}, {**FINAL, "done_reason": "length"})
        )

    assert _run(_client(handler)).done_reason == "length"


@pytest.mark.parametrize(
    ("status", "body", "error", "fragment"),
    [
        (
            400,
            {
                "error": json.dumps(
                    {
                        "error": {
                            "code": 400,
                            "message": SENTINEL,
                            "type": "exceed_context_size_error",
                            "n_prompt_tokens": 597,
                            "n_ctx": 256,
                        }
                    }
                )
            },
            ContextBudgetError,
            "597 tokens for a context of 256",
        ),
        (404, {"error": f"model {SENTINEL} not found"}, ModelNotFoundError, "make models"),
        (500, {"error": f"crashed while reading {SENTINEL}"}, InvalidResponseError, "HTTP 500"),
        (502, None, InvalidResponseError, "HTTP 502"),
    ],
)
def test_http_errors_are_typed_and_never_quote_the_server(
    status: int, body: object, error: type[Exception], fragment: str
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if body is None:
            return httpx.Response(status, content=f"<html>{SENTINEL}</html>".encode())
        return httpx.Response(status, json=body)

    with pytest.raises(error) as raised:
        _run(_client(handler))

    assert fragment in str(raised.value)
    assert SENTINEL not in str(raised.value)


@pytest.mark.parametrize(
    ("lines", "fragment"),
    [
        (b'{"response": "x"}\nnot json\n', "malformed"),
        (b'["a list"]\n', "not a JSON object"),
        (_ndjson({"response": "x"}), "without its final object"),
        (_ndjson({"response": "x"}, {**FINAL, "done_reason": "load"}), "done_reason load"),
        (_ndjson({"response": "x"}, {**FINAL, "done_reason": f"weird {SENTINEL}"}), "unrecognized"),
        (_ndjson({"response": "   "}, FINAL), "blank"),
        (_ndjson(FINAL), "blank"),
        (_ndjson({"response": "x"}, {"error": f"boom {SENTINEL}"}), "type unrecognized"),
    ],
)
def test_unusable_streams_are_invalid_responses(lines: bytes, fragment: str) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=lines)

    with pytest.raises(InvalidResponseError, match=fragment) as raised:
        _run(_client(handler))
    assert SENTINEL not in str(raised.value)


def test_a_context_error_inside_the_stream_is_41() -> None:
    inner = json.dumps({"type": "exceed_context_size_error", "n_prompt_tokens": 9, "n_ctx": 8})

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=_ndjson({"error": inner}))

    with pytest.raises(ContextBudgetError, match="9 tokens for a context of 8"):
        _run(_client(handler))


def test_a_refused_connection_is_ollama_unavailable() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    with pytest.raises(OllamaUnavailableError):
        _run(_client(handler))


@pytest.mark.parametrize("partial", [False, True])
def test_a_silent_server_hits_the_deadline_and_the_connection_is_closed(partial: bool) -> None:
    stream = Blocking([_ndjson({"response": "par"})] if partial else [])

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=stream)

    pieces: list[str] = []
    started = time.monotonic()
    with pytest.raises(GenerationTimeoutError) as raised:
        _client(handler).generate_stream(
            _request(), first_token_timeout=0.2, total_timeout=0.4, on_token=pieces.append
        )

    assert time.monotonic() - started < 3.0  # the watchdog, not the 5 s backstop or 10 s
    assert ("total" if partial else "first token") in str(raised.value)
    assert stream.closed
    assert pieces == (["par"] if partial else [])  # streamed, then reported incomplete


def test_the_first_token_cancels_the_first_token_deadline() -> None:
    timers: list[ManualTimer] = []

    def factory(seconds: float, action: Callable[[], None]) -> ManualTimer:
        timers.append(ManualTimer(seconds, action))
        return timers[-1]

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=_ndjson({"response": "hi"}, FINAL))

    _client(handler, timer_factory=factory).generate_stream(
        _request(), first_token_timeout=60.0, total_timeout=600.0
    )

    first, total = timers
    assert (first.seconds, total.seconds) == (60.0, 600.0)
    assert first.started
    assert total.started
    assert first.cancelled
    assert total.cancelled


def test_one_generation_at_a_time_and_a_failing_callback_releases_the_lock() -> None:
    release = threading.Event()
    order: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if not order:
            order.append("first started")
            return httpx.Response(200, stream=Blocking(release=release))
        order.append("second started")
        return httpx.Response(200, content=_ndjson({"response": "ok"}, FINAL))

    client = _client(handler)
    first = threading.Thread(target=lambda: _run(client))
    second = threading.Thread(target=lambda: _run(client))
    try:
        first.start()
        while not order:
            time.sleep(0.01)
        second.start()
        time.sleep(0.2)
        assert order == ["first started"]  # the second waits for the lock
    finally:
        release.set()  # never leave a thread blocked, even when the assertion fails
        first.join(5)
        if second.is_alive() or second.ident is not None:
            second.join(5)
    assert order == ["first started", "second started"]

    def boom(piece: str) -> None:
        raise RuntimeError("consumer failed")

    with pytest.raises(RuntimeError, match="consumer failed"):
        _run(client, on_token=boom)
    assert _run(client).text == "ok"


def test_bad_requests_are_refused_before_any_io() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("no request may be sent")

    client = _client(handler)
    with pytest.raises(ValueError, match="system prompt"):
        client.generate_stream(_request(system="  "), first_token_timeout=1, total_timeout=2)
    with pytest.raises(ValueError, match="deadlines"):
        client.generate_stream(_request(), first_token_timeout=3, total_timeout=2)


def test_the_http_client_is_hardened() -> None:
    client = OllamaStreamClient(BASE)._client(600.0)
    try:
        assert client.follow_redirects is False
        assert client.trust_env is False
        assert client.timeout.read == 605.0  # backstop: the total deadline plus 5 s
    finally:
        client.close()

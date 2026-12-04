"""Phase 6, B4: the UI's HTTP client is loopback-only, ignores proxies and never shows bodies."""

from __future__ import annotations

import json
import socket
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer

import httpx
import pytest
from api_client import (
    ApiClient,
    ApiConfigError,
    ApiRefusedError,
    ApiUnavailableError,
    Cut,
    Failed,
    Finished,
    Queued,
    Stage,
    Token,
    api_url_from_env,
)
from ui_support import INFO, answered, api, ndjson, result

SENTINEL = "SENTINEL_ui_5e9"


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        (None, "http://127.0.0.1:8000"),
        ("http://127.0.0.1:8000", "http://127.0.0.1:8000"),
        ("http://localhost:9000/", "http://localhost:9000"),
        ("http://[::1]:8000", "http://[::1]:8000"),
    ],
)
def test_loopback_urls_are_accepted(url: str | None, expected: str) -> None:
    env = {} if url is None else {"API_URL": url}
    assert api_url_from_env(env) == expected


@pytest.mark.parametrize(
    "url",
    [
        "http://203.0.113.10:8000",
        "https://127.0.0.1:8000",
        "http://user:pw@127.0.0.1:8000",
        "http://127.0.0.1:8000/v1",
        "http://127.0.0.1:8000/?x=1",
        "http://api:8000",
        "ftp://127.0.0.1",
        "http://127.0.0.1:99999",
    ],
)
def test_other_urls_are_refused(url: str) -> None:
    with pytest.raises(ApiConfigError):
        api_url_from_env({"API_URL": url})


def test_a_container_host_needs_the_opt_in() -> None:
    assert api_url_from_env({"API_URL": "http://api:8000", "API_ALLOW_NON_LOOPBACK": "1"}) == (
        "http://api:8000"
    )


def test_info_and_a_streamed_answer_parse_into_typed_events() -> None:
    client = ApiClient("http://127.0.0.1:8000", transport=api())

    info = client.info()
    events = list(client.ask("q", "explain", None))

    assert (info.max_question_chars, info.modes, info.languages) == (
        2000,
        ("explain", "code"),
        ("markdown", "python"),
    )
    assert events[:3] == [Queued(0), Stage("retrieving"), Stage("generating")]
    assert [e.text for e in events if isinstance(e, Token)] == ["It", "adds", "273.15", "[1]."]
    final = events[-1]
    assert isinstance(final, Finished)
    assert final.result.sources[0].cited is True


def test_a_refused_request_keeps_only_its_code() -> None:
    def busy(request: httpx.Request) -> httpx.Response:
        body = {"code": "QUEUE_FULL", "exit_code": None, "message": SENTINEL}
        return httpx.Response(429, json=body, headers={"retry-after": "30"})

    client = ApiClient("http://127.0.0.1:8000", transport=api(busy))

    with pytest.raises(ApiRefusedError) as caught:
        list(client.ask("q", "explain", None))

    assert (caught.value.code, caught.value.status) == ("QUEUE_FULL", 429)
    assert SENTINEL not in repr(caught.value)


def test_a_non_json_refusal_is_a_generic_code() -> None:
    def broken(request: httpx.Request) -> httpx.Response:
        return httpx.Response(502, content=SENTINEL.encode())

    with pytest.raises(ApiRefusedError) as caught:
        list(ApiClient("http://127.0.0.1:8000", transport=api(broken)).ask("q", "explain", None))
    assert caught.value.code == "HTTP_ERROR"


@pytest.mark.parametrize(
    "body",
    [
        ndjson({"event": "queued", "position": 0}, {"event": "token", "text": "It"}),
        ndjson({"event": "queued", "position": 0}) + b'{"event": "token", "te',
        ndjson({"event": "final", "result": {"answer": 3}}),
    ],
)
def test_a_stream_without_final_or_error_is_cut(body: bytes) -> None:
    client = ApiClient("http://127.0.0.1:8000", transport=api(body))

    events = list(client.ask("q", "explain", None))

    assert isinstance(events[-1], Cut)
    assert not any(isinstance(e, Finished) for e in events)


def test_an_in_band_error_ends_the_stream() -> None:
    body = ndjson(
        {"event": "queued", "position": 0},
        {
            "event": "error",
            "status": 504,
            "error": {"code": "GENERATION_TIMEOUT", "exit_code": 40, "message": SENTINEL},
        },
    )
    events = list(ApiClient("http://127.0.0.1:8000", transport=api(body)).ask("q", "code", None))

    assert events[-1] == Failed("GENERATION_TIMEOUT", 504)


def test_unknown_events_are_ignored() -> None:
    body = ndjson({"event": "queued", "position": 0}, {"event": "later-version"}) + answered()
    events = list(ApiClient("http://127.0.0.1:8000", transport=api(body)).ask("q", "explain", None))
    assert isinstance(events[-1], Finished)


def test_an_unreachable_api_is_unavailable() -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    client = ApiClient("http://127.0.0.1:8000", transport=api(refuse))
    with pytest.raises(ApiUnavailableError):
        list(client.ask("q", "explain", None))
    with pytest.raises(ApiUnavailableError):
        ApiClient("http://127.0.0.1:8000", transport=httpx.MockTransport(refuse)).info()


def test_the_client_sends_only_the_question_mode_and_language() -> None:
    seen: list[httpx.Request] = []
    client = ApiClient("http://127.0.0.1:8000", transport=api(seen=seen))

    list(client.ask(SENTINEL, "code", "python"))

    (request,) = seen
    assert json.loads(request.content) == {
        "question": SENTINEL,
        "mode": "code",
        "language": "python",
    }
    assert "authorization" not in request.headers


@pytest.fixture
def loopback_api_and_proxy() -> Iterator[tuple[str, list[str], str]]:
    """A real loopback 'API' (GET /info) and a toy proxy that only counts connections."""
    hits: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # http.server's method name
            body = json.dumps(INFO).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args: object) -> None:
            return

    server = HTTPServer(("127.0.0.1", 0), Handler)
    proxy = socket.socket()
    proxy.bind(("127.0.0.1", 0))
    proxy.listen(8)
    proxy.settimeout(0.2)
    stop = threading.Event()

    def count() -> None:
        while not stop.is_set():
            try:
                conn, _ = proxy.accept()
            except TimeoutError:
                continue
            hits.append("proxy")
            conn.close()

    threads = [
        threading.Thread(target=server.serve_forever, daemon=True),
        threading.Thread(target=count, daemon=True),
    ]
    for thread in threads:
        thread.start()
    try:
        yield (
            f"http://127.0.0.1:{server.server_port}",
            hits,
            f"http://127.0.0.1:{proxy.getsockname()[1]}",
        )
    finally:
        stop.set()
        server.shutdown()
        server.server_close()
        proxy.close()


def test_proxy_variables_never_see_the_request(
    loopback_api_and_proxy: tuple[str, list[str], str], monkeypatch: pytest.MonkeyPatch
) -> None:
    base, hits, proxy = loopback_api_and_proxy
    for name in ("HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy", "HTTPS_PROXY"):
        monkeypatch.setenv(name, proxy)
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)

    info = ApiClient(base).info()

    assert info.model == "fake-llm"
    assert hits == []  # with trust_env=True httpx would have sent it to the proxy (measured)
    with pytest.raises(httpx.HTTPError):  # the control: the same request with the environment
        httpx.Client(trust_env=True, timeout=2).get(f"{base}/info").raise_for_status()
    assert hits == ["proxy"]


def test_result_helper_is_complete() -> None:
    assert set(result()) == {
        "answer", "sources", "status", "warnings", "is_complete", "mode",
        "retrieval_mode", "model_digest", "omitted",
    }  # fmt: skip

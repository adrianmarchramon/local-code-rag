"""Phase 6, B2: start-up in the CLI's order, the HTTP surface, errors, /info, /health, /index.

Hermetic: the synthetic repository with the fake embedder and fake LLMs; the app is driven
through ASGI in the test's own thread (no server, no socket, no network).
"""

from __future__ import annotations

import io
import json
import logging
import socket
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from api_support import FAST, PacedLLM, make_app, running, stream
from fake_embedding import FakeEmbedding
from fake_llm import FakeLLM
from synthetic_generation_repo import QUESTION, IndexedRepo, index_repo

from src.api import service
from src.api.logs import install as install_scrubber
from src.api.settings import ApiSettings
from src.errors import (
    ExternalNetworkAccessError,
    IndexBuildError,
    IndexLockedError,
    ModelNotFoundError,
    OllamaUnavailableError,
    StaleIndexError,
)
from src.indexing import build_index as build_module
from src.indexing.build_index import ExitCode
from src.logging_config import configure_logging

SENTINEL = "SENTINEL_api_7c2"


@pytest.fixture
def indexed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[IndexedRepo]:
    yield from index_repo(tmp_path, monkeypatch)


# --- start-up ------------------------------------------------------------------------------------


@pytest.mark.anyio
async def test_resources_load_once_for_many_requests(indexed: IndexedRepo) -> None:
    loads: list[int] = []
    app = make_app(indexed, PacedLLM(), counter=loads)

    async with running(app) as client:
        for _ in range(3):
            assert (await client.get("/health")).status_code == 200
        assert (await client.get("/info")).status_code == 200
        first = await stream(app, {"question": QUESTION})
        second = await stream(app, {"question": QUESTION})

    assert loads == [1]
    assert first.kinds()[-1] == second.kinds()[-1] == "final"


@pytest.mark.anyio
async def test_start_up_runs_in_the_cli_order_with_the_guard_active(indexed: IndexedRepo) -> None:
    order: list[str] = []

    def configure() -> None:
        order.append("configure")

    def guard() -> Any:
        order.append("guard")
        from src.network_guard import NetworkGuard

        return NetworkGuard()

    def load() -> Any:
        order.append("load")
        with pytest.raises(ExternalNetworkAccessError):
            socket.getaddrinfo("example.invalid", 80)  # the service guard is already active
        from api_support import load_fn

        return load_fn(indexed, PacedLLM())()

    app = make_app(indexed, PacedLLM(), configure=configure, guard=guard, load=load)
    assert order == []  # create_app loaded nothing
    async with running(app) as client:
        assert order == ["configure", "guard", "load"]
        assert (await client.get("/health")).json()["status"] == "ok"


@pytest.mark.parametrize(
    ("error", "code"),
    [
        (StaleIndexError("x"), ExitCode.INDEX_STALE),
        (ModelNotFoundError("m"), ExitCode.MODEL_NOT_FOUND),
        (OllamaUnavailableError("x"), ExitCode.OLLAMA_UNAVAILABLE),
    ],
)
@pytest.mark.anyio
async def test_a_failed_start_up_records_its_exit_code_and_leaves_the_guard(
    indexed: IndexedRepo, error: Exception, code: ExitCode
) -> None:
    before = socket.getaddrinfo

    def load() -> Any:
        raise error

    app = make_app(indexed, PacedLLM(), load=load)
    with pytest.raises(type(error)):
        async with running(app):
            pass

    assert app.state.startup_failure is code
    assert socket.getaddrinfo is before  # the service guard was left


def test_the_real_loader_follows_the_cli_and_refuses_a_stale_index(
    indexed: IndexedRepo, monkeypatch: pytest.MonkeyPatch
) -> None:
    import src.generation.llm as llm_module

    fake = FakeLLM()
    monkeypatch.setattr(llm_module, "get_llm", lambda: fake)

    resources = service.load_serving_resources(indexed.root, indexed.rules)
    try:
        assert len(resources.nodes) == len(indexed.nodes)
        assert resources.llm is fake
        assert resources.languages == ("markdown", "python")
        assert resources.loaded.is_current()
    finally:
        resources.loaded.close()

    (indexed.root / "src" / "units" / "new.py").write_text("X = 1\n", encoding="utf-8")
    with pytest.raises(StaleIndexError):
        service.load_serving_resources(indexed.root, indexed.rules)


# --- the HTTP surface ----------------------------------------------------------------------------


@pytest.mark.parametrize("host", ["127.0.0.1:8000", "localhost", "[::1]:8000", "LOCALHOST:1"])
@pytest.mark.anyio
async def test_loopback_hosts_are_served(indexed: IndexedRepo, host: str) -> None:
    async with running(make_app(indexed, PacedLLM())) as client:
        assert (await client.get("/health", headers={"host": host})).status_code == 200


@pytest.mark.parametrize("host", ["evil.example", "evil.example:8000", "127.0.0.1.evil", ""])
@pytest.mark.anyio
async def test_a_foreign_host_is_refused_with_a_fixed_body(indexed: IndexedRepo, host: str) -> None:
    async with running(make_app(indexed, PacedLLM())) as client:
        response = await client.get("/health", headers={"host": host})

    assert response.status_code == 400
    assert response.json() == {
        "code": "HOST_NOT_ALLOWED",
        "exit_code": None,
        "message": "The Host header is not allowed.",
    }


@pytest.mark.parametrize(
    ("origin", "status"),
    [
        ("http://127.0.0.1:8000", 200),
        ("http://localhost:8501", 200),
        ("https://evil.example", 403),
        ("http://evil.example", 403),
        ("null", 403),
    ],
)
@pytest.mark.anyio
async def test_a_cross_origin_request_is_refused(
    indexed: IndexedRepo, origin: str, status: int
) -> None:
    async with running(make_app(indexed, PacedLLM())) as client:
        response = await client.get("/health", headers={"origin": origin})

    assert response.status_code == status


@pytest.mark.anyio
async def test_a_large_body_is_refused_with_or_without_content_length(
    indexed: IndexedRepo,
) -> None:
    app = make_app(indexed, PacedLLM())
    big = json.dumps({"question": "x" * 20_000}).encode()

    async with running(app) as client:
        declared = await client.post(
            "/ask", content=big, headers={"content-type": "application/json"}
        )
        chunked = await stream(app, b"", chunks=[big[:9_000], big[9_000:]])
        malformed = await stream(app, b"", chunks=[b"{}"], headers=[(b"content-length", b"12x")])

    assert declared.status_code == 413
    assert chunked.status == 413
    assert chunked.events == [
        {"code": "BODY_TOO_LARGE", "exit_code": None, "message": "The request body is too large."}
    ]
    assert malformed.status == 413


@pytest.mark.parametrize(
    "body",
    [
        {"question": SENTINEL, "unknown": SENTINEL},
        {"question": SENTINEL, "mode": SENTINEL},
        {"question": SENTINEL, "top_k": 50},
        {"question": 12},
    ],
)
@pytest.mark.anyio
async def test_an_invalid_request_is_400_without_echoing_it(
    indexed: IndexedRepo, body: dict[str, object]
) -> None:
    async with running(make_app(indexed, PacedLLM())) as client:
        response = await client.post("/ask", json=body)

    assert response.status_code == 400
    assert response.json()["code"] == "INVALID_REQUEST"
    assert SENTINEL not in response.text


@pytest.mark.anyio
async def test_non_json_bodies_and_unknown_routes_get_fixed_bodies(indexed: IndexedRepo) -> None:
    async with running(make_app(indexed, PacedLLM())) as client:
        plain = await client.post(
            "/ask",
            content=json.dumps({"question": SENTINEL}),
            headers={"content-type": "text/plain"},
        )
        broken = await client.post(
            "/ask",
            content=b'{"question": "' + SENTINEL.encode(),
            headers={"content-type": "application/json"},
        )
        missing = await client.get(f"/{SENTINEL}")
        method = await client.get("/ask")
        docs = await client.get("/docs")
        schema = await client.get("/openapi.json")

    assert (plain.status_code, broken.status_code) == (400, 400)  # a simple cross-site POST fails
    assert SENTINEL not in plain.text + broken.text + missing.text
    assert (missing.status_code, missing.json()["code"]) == (404, "NOT_FOUND")
    assert (method.status_code, method.json()["code"]) == (405, "METHOD_NOT_ALLOWED")
    assert docs.status_code == 404  # /docs is off this turn (its CDN)
    assert schema.status_code == 200


@pytest.mark.parametrize(
    ("question", "status", "code"),
    [(" ", 400, "USAGE"), ("x" * 2_001, 422, "CONTEXT_BUDGET")],
)
@pytest.mark.anyio
async def test_the_question_is_checked_before_the_first_byte(
    indexed: IndexedRepo, question: str, status: int, code: str
) -> None:
    llm = PacedLLM()
    async with running(make_app(indexed, llm)) as client:
        response = await client.post("/ask", json={"question": question})

    assert response.status_code == status
    assert response.json()["code"] == code
    assert response.headers["content-type"] == "application/json"
    assert llm.calls == 0


# --- /health and /info ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_info_carries_metadata_only(indexed: IndexedRepo) -> None:
    async with running(make_app(indexed, PacedLLM())) as client:
        info = (await client.get("/info")).json()
        health = (await client.get("/health")).json()

    assert info["max_question_chars"] == 2000
    assert info["modes"] == ["explain", "code"]
    assert info["languages"] == ["markdown", "python"]
    assert info["retrieval_mode"] == "vector"
    assert set(info["deadlines"]) == {"explain", "code"}
    assert info["index"]["nodes"] == len(indexed.nodes)
    assert info["index"]["current"] is True
    assert len(info["index"]["generation"]) == 8
    assert (info["queue_capacity"], info["index_enabled"]) == (2, False)
    assert info["model_digest"] is None  # a fake LLM has none
    assert health == {"status": "ok", "index_loaded": True, "index_current": True}


@pytest.mark.anyio
async def test_an_unhandled_error_is_a_fixed_500_and_its_message_never_reaches_the_log(
    indexed: IndexedRepo,
) -> None:
    class Exploding(PacedLLM):
        @property
        def model_digest(self) -> str:
            raise ValueError(SENTINEL)

    sink = io.StringIO()
    configure_logging(logging.DEBUG, stream=sink)
    install_scrubber()
    try:
        async with running(make_app(indexed, Exploding()), raise_app_exceptions=False) as client:
            response = await client.get("/info")
    finally:
        configure_logging()

    assert response.status_code == 500
    assert response.json() == {
        "code": "UNEXPECTED",
        "exit_code": 1,
        "message": "An unexpected error occurred; the server log has its type.",
    }
    assert SENTINEL not in sink.getvalue()
    assert '"error_type": "ValueError"' in sink.getvalue()


def test_framework_exception_logs_keep_the_type_and_drop_the_message() -> None:
    sink = io.StringIO()
    configure_logging(logging.DEBUG, stream=sink)
    assert install_scrubber() is True
    assert install_scrubber() is True  # idempotent
    try:
        for name in ("uvicorn.error", "starlette", "fastapi", "asyncio"):
            try:
                raise ValueError(f"leaked {SENTINEL}")
            except ValueError:
                logging.getLogger(name).exception("Exception in ASGI application")
    finally:
        configure_logging()

    lines = [json.loads(line) for line in sink.getvalue().splitlines()]
    assert len(lines) == 4
    assert SENTINEL not in sink.getvalue()
    assert all(line["exc_type"] == "ValueError" for line in lines)


# --- /index --------------------------------------------------------------------------------------


def _fake_build(generation: str = "g" * 32, *, new: bool = True) -> Any:
    def build(repo: Path, rules: Path) -> tuple[int, int, str, bool]:
        return (5, 5, generation, new)

    return build


@pytest.mark.anyio
async def test_index_is_off_unless_enabled(indexed: IndexedRepo) -> None:
    async with running(make_app(indexed, PacedLLM())) as client:
        response = await client.post("/index", json={})

    assert (response.status_code, response.json()["code"]) == (403, "INDEX_DISABLED")


@pytest.mark.anyio
async def test_index_refuses_another_repository_without_echoing_it(indexed: IndexedRepo) -> None:
    settings = ApiSettings(enable_index=True, heartbeat_s=0.05)
    async with running(make_app(indexed, PacedLLM(), settings=settings)) as client:
        response = await client.post("/index", json={"repo_path": f"/tmp/{SENTINEL}"})  # noqa: S108

    assert (response.status_code, response.json()["code"]) == (403, "REPO_NOT_ALLOWED")
    assert SENTINEL not in response.text


@pytest.mark.anyio
async def test_index_with_a_token_needs_it(indexed: IndexedRepo, tmp_path: Path) -> None:
    token = tmp_path / "token"
    token.write_text("s3cret\n", encoding="utf-8")
    token.chmod(0o600)
    settings = ApiSettings(enable_index=True, index_token_file=token, heartbeat_s=0.05)
    app = make_app(indexed, PacedLLM(), settings=settings, build=_fake_build())

    async with running(app) as client:
        none = await client.post("/index", json={})
        wrong = await client.post("/index", json={}, headers={"x-index-token": "nope"})
        right = await client.post("/index", json={}, headers={"x-index-token": "s3cret"})

    assert [r.status_code for r in (none, wrong, right)] == [403, 403, 200]
    assert none.json()["code"] == "INDEX_FORBIDDEN"


@pytest.mark.anyio
async def test_index_swaps_only_after_success_and_closes_the_old_generation(
    indexed: IndexedRepo,
) -> None:
    settings = ApiSettings(enable_index=True, heartbeat_s=0.05)
    app = make_app(indexed, PacedLLM(), settings=settings, build=_fake_build(new=False))

    async with running(app) as client:
        before = app.state.api.resources
        response = await client.post("/index", json={"repo_path": str(indexed.root)})
        after = app.state.api.resources
        follow_up = await stream(app, {"question": QUESTION})

    assert response.status_code == 200
    assert response.json() == {
        "indexed_files": 5,
        "chunks": 5,
        "generation": "g" * 8,
        "new_generation": False,
        "message": "The configured repository was indexed.",
    }
    assert after is not before
    assert follow_up.kinds()[-1] == "final"
    assert app.state.api.gate.running is None


@pytest.mark.parametrize(
    ("error", "status", "code"),
    [
        (IndexBuildError("x"), 500, "INDEX_BUILD"),
        (IndexLockedError("x"), 409, "INDEX_LOCKED"),
    ],
)
@pytest.mark.anyio
async def test_a_failed_build_leaves_the_served_index_untouched(
    indexed: IndexedRepo, error: Exception, status: int, code: str
) -> None:
    def build(repo: Path, rules: Path) -> tuple[int, int, str, bool]:
        raise error

    settings = ApiSettings(enable_index=True, heartbeat_s=0.05, retry_after_s=7)
    app = make_app(indexed, PacedLLM(), settings=settings, build=build)

    async with running(app) as client:
        before = app.state.api.resources
        response = await client.post("/index", json={})
        assert app.state.api.resources is before
        assert before.loaded.is_current()
        answer = await stream(app, {"question": QUESTION})

    assert (response.status_code, response.json()["code"]) == (status, code)
    assert ("retry-after" in response.headers) is (status == 409)
    assert answer.kinds()[-1] == "final"


def test_reindexing_an_unchanged_repository_creates_a_new_generation(
    indexed: IndexedRepo, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The handoff's open question, measured: a rebuild with no change reuses every embedding
    but still activates a new generation, so a loaded index is no longer current."""
    monkeypatch.setattr(build_module, "get_embedding_model", FakeEmbedding)
    before = indexed.loaded.generation

    documents, nodes, generation, new = service.build_configured_index(indexed.root, indexed.rules)

    assert (documents, nodes) == (5, len(indexed.nodes))
    assert new is True
    assert generation != before
    assert indexed.loaded.is_current() is False


@pytest.mark.anyio
async def test_asking_during_an_index_build_is_503_indexing(indexed: IndexedRepo) -> None:
    import threading

    release = threading.Event()
    entered = threading.Event()

    def build(repo: Path, rules: Path) -> tuple[int, int, str, bool]:
        entered.set()
        release.wait(timeout=10)
        return (5, 5, "h" * 32, True)

    settings = ApiSettings(enable_index=True, heartbeat_s=0.05, retry_after_s=7)
    app = make_app(indexed, PacedLLM(), settings=settings, build=build)
    import anyio

    async with running(app) as client:
        results: dict[str, Any] = {}

        async def index() -> None:
            results["index"] = await client.post("/index", json={})

        async with anyio.create_task_group() as group:
            group.start_soon(index)
            await anyio.to_thread.run_sync(entered.wait, 10)
            results["ask"] = await client.post("/ask", json={"question": QUESTION})
            results["health"] = (await client.get("/health")).json()["status"]
            results["second"] = await client.post("/index", json={})
            release.set()

    assert (results["ask"].status_code, results["ask"].json()["code"]) == (503, "INDEXING")
    assert results["ask"].headers["retry-after"] == "7"
    assert results["health"] == "indexing"
    assert (results["second"].status_code, results["second"].json()["code"]) == (
        409,
        "INDEX_LOCKED",
    )
    assert results["index"].status_code == 200


def test_fast_settings_are_loopback() -> None:
    assert FAST.host == "127.0.0.1"

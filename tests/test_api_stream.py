"""Phase 6, B3: ``POST /ask`` streams NDJSON events, queues, beats, cancels and fails in band.

Driven through the raw ASGI driver (``api_support.stream``), which sees every event as it is
sent and can leave mid-stream; fake LLMs with a controllable pace; no network.
"""

from __future__ import annotations

import contextlib
import socket
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import anyio
import pytest
from api_support import PacedLLM, Streamed, make_app, running, stream
from fake_llm import FakeLLM, FakePartial
from synthetic_generation_repo import QUESTION, IndexedRepo, index_repo

from src.api import service
from src.api.schemas import RetrievingEvent
from src.api.state import ServingResources
from src.errors import (
    ContextBudgetError,
    ExternalNetworkAccessError,
    GenerationTimeoutError,
    InvalidResponseError,
)
from src.indexing.loading import LoadResult
from src.retrieval.filters import RetrievalFilter
from src.retrieval.retriever import build_retriever, retrieve_with_report

ASK = {"question": QUESTION}


@pytest.fixture
def indexed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[IndexedRepo]:
    yield from index_repo(tmp_path, monkeypatch)


async def _until(condition: Callable[[], bool], timeout: float = 5.0) -> None:
    with anyio.fail_after(timeout):
        while not condition():
            await anyio.sleep(0.005)


@pytest.mark.anyio
async def test_events_come_in_order_and_the_pieces_add_up_to_the_final_answer(
    indexed: IndexedRepo,
) -> None:
    app = make_app(indexed, PacedLLM())
    async with running(app):
        out = await stream(app, ASK)

    assert out.status == 200
    assert out.headers["content-type"] == "application/x-ndjson"
    assert "content-length" not in out.headers
    assert out.complete
    kinds = out.kinds()
    assert kinds[:3] == ["queued", "retrieving", "generating"]
    assert kinds[-1] == "final"
    assert set(kinds[3:-1]) == {"token"}
    assert out.events[0] == {"event": "queued", "position": 0}
    final = out.events[-1]["result"]
    assert out.tokens() == final["answer"]  # the pieces are exactly what the final shows
    assert final["status"] == "answered"
    assert final["sources"]
    assert {"n", "cited"} <= set(final["sources"][0])
    assert app.state.api.gate.running is None


@pytest.mark.anyio
async def test_a_silent_generation_sends_heartbeats(indexed: IndexedRepo) -> None:
    app = make_app(indexed, PacedLLM(delay_s=0.2))
    async with running(app):
        out = await stream(app, ASK)

    assert "heartbeat" in out.kinds()
    assert out.kinds()[-1] == "final"


@pytest.mark.anyio
async def test_the_queue_holds_two_refuses_more_and_updates_positions(
    indexed: IndexedRepo,
) -> None:
    step = threading.Event()
    llm = PacedLLM(step=step)
    app = make_app(indexed, llm)
    results: dict[str, Streamed] = {}

    async with running(app) as client:
        gate = app.state.api.gate

        async def run(name: str) -> None:
            results[name] = await stream(app, ASK)

        async with anyio.create_task_group() as group:
            group.start_soon(run, "a")
            await anyio.to_thread.run_sync(llm.started.wait, 5)
            group.start_soon(run, "b")
            await _until(lambda: gate.waiting == 1)
            group.start_soon(run, "c")
            await _until(lambda: gate.waiting == 2)
            refused = await client.post("/ask", json=ASK)
            llm.step = None  # let every generation run freely from now on
            step.set()

    assert (refused.status_code, refused.json()["code"]) == (429, "QUEUE_FULL")
    assert refused.headers["retry-after"] == "7"
    queued = {
        name: [e["position"] for e in out.events if e["event"] == "queued"]
        for name, out in results.items()
    }
    assert queued == {"a": [0], "b": [1, 0], "c": [2, 1, 0]}
    assert all(out.kinds()[-1] == "final" for out in results.values())
    assert llm.calls == 3
    assert gate.running is None


@pytest.mark.anyio
async def test_a_client_that_leaves_the_queue_is_withdrawn_and_never_generates(
    indexed: IndexedRepo,
) -> None:
    step = threading.Event()
    llm = PacedLLM(step=step)
    app = make_app(indexed, llm)
    results: dict[str, Streamed] = {}

    async with running(app):
        gate = app.state.api.gate

        async def run(name: str, leave: bool = False) -> None:
            results[name] = await stream(
                app, ASK, leave_when=(lambda s: s.kinds() == ["queued"]) if leave else None
            )

        async with anyio.create_task_group() as group:
            group.start_soon(run, "a")
            await anyio.to_thread.run_sync(llm.started.wait, 5)
            group.start_soon(run, "b", True)
            await _until(lambda: "b" in results)
            assert gate.waiting == 0
            group.start_soon(run, "c")
            await _until(lambda: gate.waiting == 1)
            llm.step = None
            step.set()

    assert results["b"].kinds() == ["queued"]
    assert [e["position"] for e in results["c"].events if e["event"] == "queued"] == [1, 0]
    assert llm.calls == 2  # a and c; b never reached the model
    assert gate.running is None


@pytest.mark.anyio
async def test_a_client_that_leaves_stops_the_generation_at_its_next_piece(
    indexed: IndexedRepo,
) -> None:
    llm = PacedLLM(pieces=[f"w{i} " for i in range(40)], delay_s=0.02)
    app = make_app(indexed, llm)

    async with running(app):
        out = await stream(app, ASK, leave_when=lambda s: s.kinds().count("token") >= 3)
        await anyio.to_thread.run_sync(llm.finished.wait, 5)
        await _until(lambda: app.state.api.gate.running is None)  # released once really stopped
        stopped_at = llm.emitted
        after = await stream(app, ASK)

    assert out.kinds()[-1] == "token"  # no final: the client left
    assert 3 <= stopped_at < 40
    assert after.kinds()[-1] == "final"


@pytest.mark.anyio
async def test_the_prompt_evaluation_cannot_be_cut_but_the_first_piece_is(
    indexed: IndexedRepo,
) -> None:
    prefill = threading.Event()
    llm = PacedLLM(before=lambda: prefill.wait(5))
    app = make_app(indexed, llm)

    async with running(app):
        out = await stream(app, ASK, leave_when=lambda s: "generating" in s.kinds())
        assert app.state.api.gate.running == "ask"  # still evaluating the prompt
        prefill.set()
        await anyio.to_thread.run_sync(llm.finished.wait, 5)
        await _until(lambda: app.state.api.gate.running is None)

    assert out.kinds() == ["queued", "retrieving", "generating"]
    assert llm.emitted == 0  # stopped at its first piece


@pytest.mark.parametrize(
    ("script", "status", "code", "exit_code"),
    [
        ([GenerationTimeoutError("x")], 504, "GENERATION_TIMEOUT", 40),
        ([ContextBudgetError("x")], 422, "CONTEXT_BUDGET", 41),
        ([InvalidResponseError("x")], 502, "INVALID_RESPONSE", 42),
        (
            [FakePartial("partial words", GenerationTimeoutError("x"))],
            504,
            "GENERATION_TIMEOUT",
            40,
        ),
    ],
)
@pytest.mark.anyio
async def test_failures_after_the_first_byte_travel_in_band(
    indexed: IndexedRepo, script: list[Any], status: int, code: str, exit_code: int
) -> None:
    app = make_app(indexed, FakeLLM(script))
    async with running(app):
        out = await stream(app, ASK)

    assert out.status == 200
    assert out.kinds()[-1] == "error"
    assert "final" not in out.kinds()
    error = out.events[-1]
    assert error["status"] == status
    assert (error["error"]["code"], error["error"]["exit_code"]) == (code, exit_code)
    assert app.state.api.gate.running is None


@pytest.mark.anyio
async def test_an_index_replaced_while_waiting_is_an_in_band_503(
    indexed: IndexedRepo, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[int] = []

    def is_current(self: LoadResult) -> bool:
        calls.append(1)
        return len(calls) <= 1  # current at admission, replaced before the generation

    app = make_app(indexed, PacedLLM())
    async with running(app):
        monkeypatch.setattr(LoadResult, "is_current", is_current)
        out = await stream(app, ASK)

    assert out.kinds() == ["queued", "error"]
    assert out.events[-1]["status"] == 503
    assert out.events[-1]["error"]["code"] == "INDEX_STALE"


@pytest.mark.anyio
async def test_a_blocked_connection_degrades_the_service_until_restart(
    indexed: IndexedRepo,
) -> None:
    app = make_app(indexed, FakeLLM([ExternalNetworkAccessError("connect", "203.0.113.10:80")]))
    async with running(app) as client:
        out = await stream(app, ASK)
        refused = await client.post("/ask", json=ASK)
        health = (await client.get("/health")).json()["status"]

    assert out.events[-1]["error"]["code"] == "EXTERNAL_NETWORK"
    assert (refused.status_code, refused.json()["code"]) == (503, "DEGRADED")
    assert health == "degraded"


@pytest.mark.anyio
async def test_a_blocked_attempt_that_was_caught_still_degrades(indexed: IndexedRepo) -> None:
    def sneaky() -> None:
        # a library that swallows the error: the guard still recorded the attempt
        with contextlib.suppress(ExternalNetworkAccessError):
            socket.create_connection(("203.0.113.10", 80), timeout=1)

    app = make_app(indexed, PacedLLM(before=sneaky))
    async with running(app) as client:
        out = await stream(app, ASK)
        await _until(lambda: app.state.api.degraded)
        refused = await client.post("/ask", json=ASK)

    assert out.kinds()[-1] == "final"
    assert refused.json()["code"] == "DEGRADED"


@pytest.mark.anyio
async def test_the_same_request_gives_the_same_bytes(indexed: IndexedRepo) -> None:
    app = make_app(indexed, FakeLLM(["It adds 273.15 [1]."]))
    async with running(app):
        first = await stream(app, ASK)
        second = await stream(app, ASK)

    assert first.events == second.events


def test_the_injected_retriever_matches_the_default_path(indexed: IndexedRepo) -> None:
    """Owner's D1: the pipeline built at start-up gives what retrieve_with_report gives."""
    pipeline = build_retriever(indexed.loaded.index, indexed.nodes)
    resources = ServingResources(indexed.nodes, indexed.loaded, pipeline, FakeLLM(), ("python",))
    emitted: list[Any] = []
    adapter = service._StageRetriever(resources, emitted.append)

    for language, filters in [
        (None, RetrievalFilter()),
        ("python", RetrievalFilter()),
        (None, RetrievalFilter(directory="src/units")),
    ]:
        ours = adapter(indexed.loaded.index, indexed.nodes, QUESTION, language, filters=filters)
        default = retrieve_with_report(
            indexed.loaded.index, indexed.nodes, QUESTION, language, filters=filters
        )
        assert [(n.node.node_id, n.score) for n in ours.nodes_with_scores()] == [
            (n.node.node_id, n.score) for n in default.nodes_with_scores()
        ]
    assert emitted == [RetrievingEvent()] * 3


@pytest.mark.anyio
async def test_a_stale_index_at_admission_is_an_http_503_before_any_event(
    indexed: IndexedRepo, monkeypatch: pytest.MonkeyPatch
) -> None:
    llm = PacedLLM()
    app = make_app(indexed, llm)
    async with running(app) as client:
        monkeypatch.setattr(LoadResult, "is_current", lambda self: False)
        response = await client.post("/ask", json=ASK)
        health = (await client.get("/health")).json()

    assert (response.status_code, response.json()["code"]) == (503, "INDEX_STALE")
    assert response.headers["content-type"] == "application/json"
    assert llm.calls == 0
    assert app.state.api.gate.running is None
    assert health["index_current"] is False

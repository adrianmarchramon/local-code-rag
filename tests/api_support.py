"""Helpers for the Phase 6 API tests: a paced fake LLM, the app over the synthetic repository,
an httpx client through ASGI and a raw ASGI driver for streaming and disconnects.

No Ollama, no network, never the corpus: the synthetic repository of
``synthetic_generation_repo`` with the fake embedder, and fake LLMs.

Not a test module (pytest does not collect it).
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from typing import Any

import anyio
import httpx
from fake_llm import FAKE_MODEL
from synthetic_generation_repo import IndexedRepo

from src.api.main import Deps, create_app
from src.api.settings import ApiSettings
from src.api.state import ServingResources
from src.generation.types import DONE_STOP, Completion, LocalLLM, Prompt, TokenCallback
from src.indexing.loading import load_index_with_report
from src.network_guard import NetworkGuard
from src.retrieval.retriever import build_retriever

BASE_URL = "http://127.0.0.1:8000"
FAST = ApiSettings(heartbeat_s=0.05, retry_after_s=7)


def completion(text: str, prompt: Prompt) -> Completion:
    return Completion(
        text=text,
        done_reason=DONE_STOP,
        model=FAKE_MODEL,
        model_digest=None,
        prompt_eval_count=len(prompt.system + prompt.user) // 3,
        prompt_eval_cached_count=0,
        eval_count=len(text.split()),
        total_duration_ns=1_000_000,
        load_duration_ns=0,
        prompt_eval_duration_ns=500_000,
        eval_duration_ns=500_000,
        first_token_ms=1.0,
    )


@dataclass
class PacedLLM:
    """Streams ``pieces`` one by one: after ``delay_s`` each, or each time ``step`` is set.

    ``started`` is set when ``complete`` begins; ``emitted`` counts the pieces handed to
    ``on_token`` (an exception from it, the cancellation, stops the stream like Ollama's).
    """

    pieces: Sequence[str] = ("It adds ", "273.15 ", "[1].")
    delay_s: float = 0.0
    step: threading.Event | None = None
    started: threading.Event = field(default_factory=threading.Event)
    finished: threading.Event = field(default_factory=threading.Event)
    emitted: int = 0
    calls: int = 0
    before: Callable[[], object] | None = None

    def complete(self, prompt: Prompt, *, on_token: TokenCallback | None = None) -> Completion:
        self.calls += 1
        self.started.set()
        try:
            if self.before is not None:
                self.before()
            for piece in self.pieces:
                step = self.step  # a test may drop it (None) to let the rest run freely
                if step is not None:
                    if not step.wait(timeout=10):
                        raise TimeoutError("the test never released the paced LLM")
                    step.clear()
                elif self.delay_s:
                    time.sleep(self.delay_s)
                if on_token is not None:
                    on_token(piece)
                self.emitted += 1
            return completion("".join(self.pieces), prompt)
        finally:
            self.finished.set()


def load_fn(
    indexed: IndexedRepo, llm: LocalLLM, counter: list[int] | None = None
) -> Callable[[], ServingResources]:
    """A fresh LoadResult over the synthetic index each time (the app closes what it loads)."""

    def load() -> ServingResources:
        if counter is not None:
            counter.append(1)
        loaded = load_index_with_report(indexed.nodes, repo_path=indexed.root)
        pipeline = build_retriever(loaded.index, indexed.nodes)
        languages = tuple(sorted({str(n.metadata["language"]) for n in indexed.nodes}))
        return ServingResources(indexed.nodes, loaded, pipeline, llm, languages)

    return load


def make_app(
    indexed: IndexedRepo,
    llm: LocalLLM,
    *,
    settings: ApiSettings = FAST,
    counter: list[int] | None = None,
    **overrides: Any,
) -> Any:
    deps = Deps(
        load=load_fn(indexed, llm, counter),
        guard=lambda: NetworkGuard(),
        repo=indexed.root,
        rules=indexed.rules,
        # hermetic: never the provisioned data/docs-ui (tests pass fake assets explicitly)
        docs_root=indexed.root.parent / "docs-ui-absent",
    )
    return create_app(settings, deps=replace(deps, **overrides))


@asynccontextmanager
async def running(
    app: Any, *, raise_app_exceptions: bool = True
) -> AsyncIterator[httpx.AsyncClient]:
    """The app's lifespan plus an httpx client through ASGI (same thread: the guard nests)."""
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=raise_app_exceptions)
        async with httpx.AsyncClient(transport=transport, base_url=BASE_URL) as client:
            yield client


@dataclass
class Streamed:
    status: int | None = None
    headers: dict[str, str] = field(default_factory=dict)
    events: list[dict[str, Any]] = field(default_factory=list)
    complete: bool = False

    def kinds(self) -> list[str]:
        return [str(e["event"]) for e in self.events]

    def tokens(self) -> str:
        return "".join(str(e["text"]) for e in self.events if e["event"] == "token")


async def stream(
    app: Any,
    body: dict[str, Any] | bytes,
    *,
    path: str = "/ask",
    headers: Sequence[tuple[bytes, bytes]] = (),
    leave_when: Callable[[Streamed], bool] | None = None,
    chunks: Sequence[bytes] | None = None,
    on_event: Callable[[Streamed], None] | None = None,
) -> Streamed:
    """Drive the ASGI app directly: incremental events, and a client that leaves on demand."""
    raw = body if isinstance(body, bytes) else json.dumps(body).encode()
    parts = list(chunks) if chunks is not None else [raw]
    out = Streamed()
    gone = anyio.Event()
    pending = b""

    async def receive() -> dict[str, Any]:
        if parts:
            part = parts.pop(0)
            return {"type": "http.request", "body": part, "more_body": bool(parts)}
        await gone.wait()
        return {"type": "http.disconnect"}

    async def send(message: dict[str, Any]) -> None:
        nonlocal pending
        if gone.is_set():
            raise OSError("the client has gone")
        if message["type"] == "http.response.start":
            out.status = int(message["status"])
            out.headers = {k.decode(): v.decode() for k, v in message["headers"]}
            return
        pending += message.get("body", b"")
        while b"\n" in pending:
            line, pending = pending.split(b"\n", 1)
            if line.strip():
                out.events.append(json.loads(line))
                if on_event is not None:
                    on_event(out)
                if leave_when is not None and leave_when(out):
                    gone.set()
        if not message.get("more_body", False):
            if pending.strip() and out.headers.get("content-type", "").startswith(
                "application/json"
            ):
                out.events.append(json.loads(pending))
            out.complete = True

    declared = [] if chunks is not None else [(b"content-length", str(len(raw)).encode())]
    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "root_path": "",
        "headers": [
            (b"host", b"127.0.0.1:8000"),
            (b"content-type", b"application/json"),
            *declared,
            *headers,
        ],
        "client": ("127.0.0.1", 50000),
        "server": ("127.0.0.1", 8000),
        "state": {},
    }
    await app(scope, receive, send)
    return out

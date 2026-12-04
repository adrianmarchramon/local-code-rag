"""Phase 6, Step 4: ``POST /ask`` as an NDJSON stream (owner's F6-P1 and F6-P5).

:class:`AskRun` turns one admitted (or waiting) request into events:

1. ``queued`` with the position, again when it changes, and ``heartbeat`` while it waits;
2. once admitted, :func:`src.api.service.answer` runs in the service's single heavy-operation
   thread (never the default thread pool, so ``/health`` and ``/info`` never wait behind it);
   ``on_token`` and the stage adapters run in that thread and publish to an ``asyncio.Queue``
   with ``loop.call_soon_threadsafe``; the stream forwards them, with a ``heartbeat`` after
   ``heartbeat_s`` of silence;
3. ``final`` with the complete result, or ``error`` with the code and the status the failure
   would have had (the response is already 200). A cancellation emits nothing: the client left.

The gate is released by the work's own completion callback, never because the client left: a
cancelled generation holds the gate until it has really stopped (at its next piece).
:meth:`AskRun.close` (idempotent) withdraws a waiting request, releases one admitted but never
started, and sets the cancel flag; :class:`NdjsonStream` always calls it, also when the
connection breaks before the first event.

:class:`NdjsonStream` sends the events while it listens for ``http.disconnect`` (Uvicorn 0.54
speaks ASGI spec 2.3, read in its source); a send that fails counts as a disconnect too.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections.abc import AsyncGenerator
from typing import TYPE_CHECKING, Any, Final

import anyio
from pydantic import BaseModel
from starlette.responses import Response

from src.api.errors import RequestCancelledError, error_for
from src.api.mapping import to_response
from src.api.middleware import Message, Receive, Scope, Send
from src.api.schemas import (
    AskRequest,
    ErrorBody,
    ErrorEvent,
    FinalEvent,
    HeartbeatEvent,
    QueuedEvent,
)
from src.api.service import answer
from src.errors import LocalStackError

if TYPE_CHECKING:
    from src.api.gate import Ticket
    from src.api.state import AppState
    from src.generation.answer import Answer

logger = logging.getLogger(__name__)
_COMPONENT: Final = "api"
MEDIA_TYPE: Final = "application/x-ndjson"


class _Done:
    """Marks the end of the work in the event queue."""


def _retrieve(future: asyncio.Future[Any]) -> None:
    """Mark the work's exception as seen (a cancelled stream never reads it)."""
    if not future.cancelled():
        future.exception()


class AskRun:
    """One ``/ask`` from admission to its last event (see the module docstring)."""

    def __init__(self, state: AppState, ticket: Ticket, request: AskRequest) -> None:
        self.state = state
        self.ticket = ticket
        self.request = request
        self.cancelled = threading.Event()
        self.submitted = False
        self.closed = False
        self.outcome = "cancelled"
        self.waited_ms: float | None = None
        self.started = time.perf_counter()

    def _elapsed_s(self) -> float:
        return round(time.perf_counter() - self.started, 1)

    async def events(self) -> AsyncGenerator[BaseModel, None]:
        state = self.state
        heartbeat = state.settings.heartbeat_s
        try:
            position = -1
            while not self.ticket.admitted:
                now = state.gate.position(self.ticket)
                if now != position:
                    position = now
                    yield QueuedEvent(position=position)
                self.ticket.changed.clear()
                try:
                    await asyncio.wait_for(self.ticket.changed.wait(), timeout=heartbeat)
                except TimeoutError:
                    yield HeartbeatEvent(elapsed_s=self._elapsed_s())
            self.waited_ms = round((time.perf_counter() - self.started) * 1000, 1)
            yield QueuedEvent(position=0)
            async for event in self._run(heartbeat):
                yield event
        finally:
            self.close()

    async def _run(self, heartbeat: float) -> AsyncGenerator[BaseModel, None]:
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[BaseModel | _Done] = asyncio.Queue()

        def emit(event: BaseModel) -> None:
            loop.call_soon_threadsafe(queue.put_nowait, event)

        future = loop.run_in_executor(
            self.state.executor, answer, self.state.resources, self.request, emit, self.cancelled
        )
        self.submitted = True
        future.add_done_callback(_retrieve)  # also when nobody waits for it any more
        future.add_done_callback(lambda _: self.state.release())
        future.add_done_callback(lambda _: queue.put_nowait(_Done()))
        while True:
            try:
                item = await asyncio.wait_for(queue.get(), timeout=heartbeat)
            except TimeoutError:
                yield HeartbeatEvent(elapsed_s=self._elapsed_s())
                continue
            if isinstance(item, _Done):
                break
            yield item
        try:
            result: Answer = future.result()
        except RequestCancelledError:
            return
        except LocalStackError as error:
            info = error_for(error)
            self.outcome = info.code
            if info.degrades:
                self.state.mark_degraded(info.code)
            yield ErrorEvent(
                status=info.status,
                error=ErrorBody(code=info.code, exit_code=info.exit_code, message=info.message),
            )
            return
        self.outcome = result.status.value
        yield FinalEvent(result=to_response(result))

    def close(self) -> None:
        """Idempotent clean-up: withdraw or release what nothing else will, stop the work."""
        if self.closed:
            return
        self.closed = True
        self.cancelled.set()  # a running generation stops at its next piece; harmless once done
        if not self.submitted:
            if self.ticket.admitted:
                self.state.release()  # admitted but never started: nothing else releases it
            else:
                self.state.gate.abandon(self.ticket)
        logger.info(
            "api.ask",
            extra={
                "component": _COMPONENT,
                "outcome": self.outcome,
                "mode": self.request.mode.value,
                "waited_ms": self.waited_ms,
                "total_ms": round((time.perf_counter() - self.started) * 1000, 1),
            },
        )


class NdjsonStream(Response):
    """An ASGI response streaming one JSON object per line; it stops when the client leaves."""

    media_type = MEDIA_TYPE

    def __init__(self, run: AskRun) -> None:
        # Like Starlette's StreamingResponse: no ``body``, so no Content-Length header.
        self.run = run
        self.status_code = 200
        self.background = None
        self.init_headers({"cache-control": "no-store", "x-content-type-options": "nosniff"})

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        events = self.run.events()
        try:
            await send({"type": "http.response.start", "status": 200, "headers": self.raw_headers})
            async with anyio.create_task_group() as group:

                async def listen() -> None:
                    while True:
                        message: Message = await receive()
                        if message["type"] == "http.disconnect":
                            self.run.cancelled.set()
                            group.cancel_scope.cancel()
                            return

                group.start_soon(listen)
                try:
                    async for event in events:
                        line = event.model_dump_json() + "\n"
                        await send(
                            {"type": "http.response.body", "body": line.encode(), "more_body": True}
                        )
                    await send({"type": "http.response.body", "body": b"", "more_body": False})
                finally:
                    group.cancel_scope.cancel()
        except OSError:
            self.run.cancelled.set()  # the connection broke while sending
        finally:
            with anyio.CancelScope(shield=True):
                await events.aclose()
            self.run.close()

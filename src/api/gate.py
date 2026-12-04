"""Phase 6, Step 4: one heavy operation at a time, with a bounded queue of waiting answers.

A heavy operation is an answer (``/ask``) or an index build (``/index``); they share the local
model server, the CPU and the index, so only one runs (owner's F6-P5, F6-G2.2-3):

* an answer starts at once when nothing runs; otherwise it waits in a FIFO of at most
  ``capacity`` answers (2: up to three in flight); one more is refused (``QUEUE_FULL``, 429);
* during an index build an answer is refused (``INDEXING``, 503), never queued;
* an index build never waits: it starts only when nothing runs and nothing waits;
* a waiting answer whose client leaves is withdrawn (:meth:`HeavyGate.abandon`); a running
  operation is released only when its work really ends (:meth:`HeavyGate.release`), not when
  its client leaves, so two operations never overlap.

Every method runs in the event-loop thread (the endpoints and the executor's done-callback
call them there), so there is no lock: the gate is not thread-safe by design.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Literal

from src.api.errors import ApiError

Kind = Literal["ask", "index"]


@dataclass(eq=False)
class Ticket:
    """A place in the gate: ``admitted`` once it may run; ``changed`` wakes its stream."""

    admitted: bool = False
    changed: asyncio.Event = field(default_factory=asyncio.Event)


class HeavyGate:
    def __init__(self, capacity: int) -> None:
        if capacity < 0:
            raise ValueError("the queue capacity cannot be negative")
        self._capacity = capacity
        self._running: Kind | None = None
        self._waiting: list[Ticket] = []

    @property
    def running(self) -> Kind | None:
        return self._running

    @property
    def waiting(self) -> int:
        return len(self._waiting)

    def admit_ask(self) -> Ticket:
        """A ticket for an answer, admitted or waiting; ``ApiError`` when it cannot wait."""
        if self._running == "index":
            raise ApiError("INDEXING")
        ticket = Ticket()
        if self._running is None and not self._waiting:
            self._running = "ask"
            ticket.admitted = True
            return ticket
        if len(self._waiting) >= self._capacity:
            raise ApiError("QUEUE_FULL")
        self._waiting.append(ticket)
        return ticket

    def position(self, ticket: Ticket) -> int:
        """Requests ahead of ``ticket``: 0 once admitted, else its place plus the running one."""
        if ticket.admitted:
            return 0
        return self._waiting.index(ticket) + 1

    def try_start_index(self) -> bool:
        if self._running is not None or self._waiting:
            return False
        self._running = "index"
        return True

    def abandon(self, ticket: Ticket) -> None:
        """Withdraw a waiting ticket (its client left); an admitted one is left to release()."""
        if ticket in self._waiting:
            self._waiting.remove(ticket)
            self._notify()

    def release(self) -> None:
        """The running operation ended: admit the next waiting answer, if any."""
        if self._running is None:
            raise RuntimeError("release() without a running operation")
        if self._waiting:
            nxt = self._waiting.pop(0)
            nxt.admitted = True
            self._running = "ask"
            nxt.changed.set()
            self._notify()
        else:
            self._running = None

    def _notify(self) -> None:
        for ticket in self._waiting:
            ticket.changed.set()

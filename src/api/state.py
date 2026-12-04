"""Phase 6, Step 2: the typed state the app keeps in ``app.state`` (no module-level globals).

:class:`ServingResources` is what the ``lifespan`` loads once: the repository's nodes, the
verified index (its :class:`~src.indexing.loading.LoadResult`, which answers ``is_current()``
and is closed on shutdown), the retrieval pipeline built once (owner's D1) and the verified
local LLM. It is replaced as a whole after a successful ``/index`` and never mutated.

:class:`AppState` adds the API settings, the heavy-operation gate, the single-thread executor
where answers and builds run, the network guard and the degraded flag (set after a blocked
connection, 14, or a failed telemetry control, 37; only a restart clears it).
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Protocol

from src.api.gate import HeavyGate
from src.api.settings import ApiSettings

if TYPE_CHECKING:
    from llama_index.core.schema import BaseNode

    from src.api.docs_ui import DocsAssets
    from src.generation.types import LocalLLM
    from src.indexing.loading import LoadResult
    from src.network_guard import NetworkGuard
    from src.retrieval.filters import RetrievalFilter
    from src.retrieval.retriever import RetrievalReport


logger = logging.getLogger(__name__)
_COMPONENT: Final = "api"


class Pipeline(Protocol):
    """The part of :class:`~src.retrieval.retriever.RetrievalPipeline` the API uses."""

    def run(
        self,
        query: str,
        *,
        language: str | None = None,
        filters: RetrievalFilter | None = None,
    ) -> RetrievalReport: ...


@dataclass(frozen=True, slots=True)
class ServingResources:
    nodes: Sequence[BaseNode]
    loaded: LoadResult
    pipeline: Pipeline
    llm: LocalLLM
    languages: tuple[str, ...]

    @property
    def generation(self) -> str:
        return self.loaded.generation


@dataclass(slots=True)
class AppState:
    settings: ApiSettings
    resources: ServingResources
    gate: HeavyGate
    executor: ThreadPoolExecutor
    guard: NetworkGuard | None = None
    index_token: str | None = None
    degraded: bool = False
    violations_seen: int = 0
    docs: DocsAssets | None = None  # verified at start-up; None: /docs is 404

    def mark_degraded(self, reason: str) -> None:
        """Refuse every later answer until a restart (14 or 37; see the module docstring)."""
        if not self.degraded:
            self.degraded = True
            logger.critical("api.degraded", extra={"component": _COMPONENT, "reason": reason})

    def check_guard(self) -> None:
        """A blocked attempt the guard recorded (even one a caller caught) degrades too."""
        if self.guard is not None and len(self.guard.violations) > self.violations_seen:
            self.violations_seen = len(self.guard.violations)
            self.mark_degraded("EXTERNAL_NETWORK")

    def release(self) -> None:
        """The heavy operation ended: free the gate, then look at the guard."""
        self.gate.release()
        self.check_guard()

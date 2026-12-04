"""Phase 6, Steps 2 and 4: the API's use cases, separated from HTTP (transport lives in main.py).

* :func:`load_serving_resources` loads what the ``lifespan`` keeps, in the CLI's order: the
  repository's nodes, the verified index (``load_index_with_report``: a stale index is exit
  35), the retrieval pipeline built once (``build_retriever``, owner's D1) and the verified
  local LLM (``get_llm``: a missing model is 12, an unreachable server 11). It runs once per
  process and after a successful ``/index``; never per request.
* :func:`answer` is one ``/ask``: it calls :func:`src.generation.answer.answer_question` (the
  only generation path) with two thin adapters that report the stages without changing them:
  the retriever adapter emits ``retrieving`` and calls the pipeline built at start-up, the LLM
  adapter emits ``generating`` and delegates. ``on_token`` relays each piece and raises
  :class:`~src.api.errors.RequestCancelledError` once the client has left, which closes the
  stream to Ollama (cancellation works from the first piece on: retrieval and the prompt's
  evaluation cannot be cut). The index must still be current right before it starts (35).
* :func:`rebuild` is one ``/index`` of the configured repository: build first, then load the
  new generation; the caller swaps the resources only when both succeed.

Everything here is synchronous and runs in the service's single heavy-operation thread.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

from src.api.errors import RequestCancelledError
from src.api.schemas import AskRequest, GeneratingEvent, RetrievingEvent, TokenEvent
from src.api.state import ServingResources
from src.errors import StaleIndexError
from src.generation.types import Completion, LocalLLM, Prompt, TokenCallback

if TYPE_CHECKING:
    from llama_index.core import VectorStoreIndex
    from llama_index.core.schema import BaseNode
    from pydantic import BaseModel

    from src.generation.answer import Answer
    from src.retrieval.filters import RetrievalFilter
    from src.retrieval.retriever import RetrievalReport

logger = logging.getLogger(__name__)
_COMPONENT: Final = "api"
Emit = Callable[["BaseModel"], None]


def _ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 1)


def load_serving_resources(repo: Path, rules: Path) -> ServingResources:
    """Nodes -> verified index -> retrieval pipeline -> verified LLM (see the module docstring).

    The caller has already called ``configure_local_models()`` and entered the network guard.
    """
    from src.generation.llm import get_llm
    from src.indexing.build_index import load_index_with_report
    from src.ingestion.chunker import chunk_documents
    from src.ingestion.loader import load_repository
    from src.retrieval.retriever import build_retriever

    stages: dict[str, float] = {}
    started = time.perf_counter()
    nodes = chunk_documents(load_repository(repo, rules_file=rules))
    stages["nodes_ms"] = _ms(started)
    started = time.perf_counter()
    loaded = load_index_with_report(nodes, repo_path=repo)
    stages["index_ms"] = _ms(started)
    ready = False
    try:
        started = time.perf_counter()
        pipeline = build_retriever(loaded.index, nodes, node_digest=loaded.manifest.node_digest)
        stages["retriever_ms"] = _ms(started)
        started = time.perf_counter()
        llm = get_llm()
        stages["llm_ms"] = _ms(started)
        ready = True
    finally:
        if not ready:
            loaded.close()
    languages = tuple(sorted({str(node.metadata.get("language")) for node in nodes}))
    logger.info(
        "api.resources_loaded",
        extra={
            "component": _COMPONENT,
            "nodes": len(nodes),
            "index_generation": loaded.generation,
            "languages": len(languages),
            **stages,
        },
    )
    return ServingResources(nodes, loaded, pipeline, llm, languages)


class _StageRetriever:
    """``answer_question``'s retriever: emits ``retrieving``, then runs the start-up pipeline."""

    def __init__(self, resources: ServingResources, emit: Emit) -> None:
        self._resources = resources
        self._emit = emit

    def __call__(
        self,
        index: VectorStoreIndex,
        nodes: Sequence[BaseNode],
        query: str,
        language: str | None = None,
        *,
        filters: RetrievalFilter | None = None,
    ) -> RetrievalReport:
        self._emit(RetrievingEvent())
        return self._resources.pipeline.run(query, language=language, filters=filters)


class _StageLLM:
    """The verified LLM, unchanged, announcing ``generating`` when the model is called."""

    def __init__(self, inner: LocalLLM, emit: Emit) -> None:
        self._inner = inner
        self._emit = emit

    def complete(self, prompt: Prompt, *, on_token: TokenCallback | None = None) -> Completion:
        self._emit(GeneratingEvent())
        return self._inner.complete(prompt, on_token=on_token)


def answer(
    resources: ServingResources,
    request: AskRequest,
    emit: Emit,
    cancelled: threading.Event,
) -> Answer:
    """One ``/ask`` through the Phase 5 path (see the module docstring)."""
    from src.generation.answer import answer_question
    from src.retrieval.filters import RetrievalFilter

    if not resources.loaded.is_current():
        raise StaleIndexError("the loaded index generation was replaced by another build")

    def on_token(piece: str) -> None:
        if cancelled.is_set():
            raise RequestCancelledError
        emit(TokenEvent(text=piece))

    return answer_question(
        resources.loaded.index,
        resources.nodes,
        request.question,
        request.language,
        filters=RetrievalFilter(file_path=request.file_path, directory=request.directory),
        mode=request.mode,
        llm=_StageLLM(resources.llm, emit),
        retriever=_StageRetriever(resources, emit),
        on_token=on_token,
    )


@dataclass(frozen=True, slots=True)
class Rebuilt:
    resources: ServingResources
    documents: int
    nodes: int
    generation: str
    new_generation: bool


BuildFn = Callable[[Path, Path], tuple[int, int, str, bool]]
LoadFn = Callable[[], ServingResources]


def build_configured_index(repo: Path, rules: Path) -> tuple[int, int, str, bool]:
    """Build (or refresh) the index of ``repo``: documents, nodes, generation, new generation."""
    from src.indexing.build_index import build_index_with_report

    report = build_index_with_report(repo, rules_file=rules).report
    return (
        report.documents,
        report.nodes,
        report.generation,
        report.generation != report.previous_generation,
    )


def rebuild(repo: Path, rules: Path, build: BuildFn, load: LoadFn) -> Rebuilt:
    """Build first, then load the new generation; the old resources stay untouched."""
    started = time.perf_counter()
    documents, nodes, generation, new_generation = build(repo, rules)
    resources = load()
    logger.info(
        "api.index_rebuilt",
        extra={
            "component": _COMPONENT,
            "documents": documents,
            "nodes": nodes,
            "index_generation": generation,
            "new_generation": new_generation,
            "duration_ms": _ms(started),
        },
    )
    return Rebuilt(resources, documents, nodes, generation, new_generation)

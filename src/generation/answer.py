"""Phase 5, Step 6 (B2): the complete pipeline, question → retrieval → generation → answer.

:func:`answer_question` is what Phase 6 (``answer_question(index, nodes, question,
language=…)``, then ``.text`` and ``.sources``) and the evaluation call. One path, in order:

1. the question's own rules (:func:`src.generation.prompt.check_question`) before anything
   is embedded: empty is exit 2, over ``MAX_QUESTION_CHARS`` is exit 41;
2. one retrieval (``retrieve_with_report``, the configured mode; ``language`` filters the
   code's language label, not the answer's language);
3. no results → a fixed abstention, **without touching the LLM** (owner's decision);
4. :func:`build_prompt` → the LLM (:func:`get_llm` unless injected) → ``complete()`` →
   :func:`judge` → the presentation of :mod:`src.generation.render`.

Errors are the typed ones and propagate (a deadline never returns a partial answer as an
answer, G7). ``on_token`` receives the text as it is shown: the guarded model text while it
streams, then the closing of an open fence and the footer, so the pieces add up exactly to
``Answer.text``. The index is only read: asking never re-indexes. One ``generation.answer``
log event per question, metadata only (never the question, the answer, the prompt or code).

``python -m src.generation.answer`` runs the CLI (:mod:`src.generation.cli`); unlike the
document's ``__main__``, it loads the verified index and never rebuilds it.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Final, Protocol

from src.errors import LocalStackError
from src.generation.prompt import build_prompt, check_question
from src.generation.render import NO_RESULTS_TEXT, MarkdownGuard, footer
from src.generation.types import AnswerMode, GenerationSettings, LocalLLM, TokenCallback
from src.generation.verdict import AnswerStatus, Source, VerdictWarning, judge

if TYPE_CHECKING:
    from llama_index.core import VectorStoreIndex
    from llama_index.core.schema import BaseNode, NodeWithScore

    from src.retrieval.filters import RetrievalFilter
    from src.retrieval.retriever import RetrievalReport

logger = logging.getLogger(__name__)
_COMPONENT: Final = "generation"


@dataclass(frozen=True, slots=True)
class Answer:
    """The document's ``Answer(text, sources)``, plus additive fields with defaults.

    ``text`` is what a user sees (guarded model text and footer); ``raw_text`` is the
    model's text untouched (empty when the model was not called). ``sources`` are exactly
    the snippets the model saw, in ``[n]`` order (Phase 6 keeps the first five keys).
    """

    text: str = field(repr=False)
    sources: list[Source] = field(repr=False)
    status: AnswerStatus = AnswerStatus.ANSWERED
    warnings: tuple[VerdictWarning, ...] = ()
    is_complete: bool = True
    raw_text: str = field(default="", repr=False)
    omitted: int = 0
    mode: AnswerMode = AnswerMode.EXPLAIN
    retrieval_mode: str | None = None
    model_digest: str | None = None


class Retriever(Protocol):
    """``retrieve_with_report``'s call shape (injected in tests and by the evaluation)."""

    def __call__(
        self,
        index: VectorStoreIndex,
        nodes: Sequence[BaseNode],
        query: str,
        language: str | None = None,
        *,
        filters: RetrievalFilter | None = None,
    ) -> RetrievalReport: ...


def _emit(on_token: TokenCallback | None, text: str) -> None:
    if on_token is not None and text:
        on_token(text)


def _default_retriever() -> Retriever:
    from src.retrieval.retriever import retrieve_with_report

    return retrieve_with_report


def _default_llm() -> LocalLLM:
    from src.generation.llm import get_llm

    return get_llm()


def answer_question(
    index: VectorStoreIndex,
    nodes: Sequence[BaseNode],
    query: str,
    language: str | None = None,
    *,
    filters: RetrievalFilter | None = None,
    mode: AnswerMode = AnswerMode.EXPLAIN,
    llm: LocalLLM | None = None,
    retriever: Retriever | None = None,
    settings: GenerationSettings | None = None,
    on_token: TokenCallback | None = None,
) -> Answer:
    """Answer ``query`` from the indexed code (see the module docstring)."""
    started = time.perf_counter()
    metrics: dict[str, object] = {"component": _COMPONENT, "mode": mode.value}
    try:
        chosen = GenerationSettings.from_config() if settings is None else settings
        check_question(query, chosen)
        retrieve = _default_retriever() if retriever is None else retriever
        report = retrieve(index, nodes, query, language, filters=filters)
        retrieved = report.nodes_with_scores()
        metrics.update(retrieval_mode=report.mode.value, retrieved=len(retrieved))
        metrics["retrieval_ms"] = round((time.perf_counter() - started) * 1000, 1)
        if not retrieved:
            _emit(on_token, NO_RESULTS_TEXT)
            answer = Answer(
                text=NO_RESULTS_TEXT,
                sources=[],
                status=AnswerStatus.ABSTAINED,
                mode=mode,
                retrieval_mode=report.mode.value,
            )
        else:
            answer = _generate(query, retrieved, mode, chosen, llm, on_token, report, metrics)
    except LocalStackError as error:
        _log("failed", metrics, started, error_type=type(error).__name__)
        raise
    except KeyboardInterrupt:
        _log("interrupted", metrics, started, error_type="KeyboardInterrupt")
        raise
    _log(
        answer.status.value,
        metrics,
        started,
        warnings=[w.value for w in answer.warnings],
        source_count=len(answer.sources),
        cited_count=sum(1 for s in answer.sources if s["cited"]),
        omitted=answer.omitted,
        complete=answer.is_complete,
        model_digest=None if answer.model_digest is None else answer.model_digest[:12],
        no_results=not answer.raw_text,
    )
    return answer


def _generate(
    query: str,
    retrieved: list[NodeWithScore],
    mode: AnswerMode,
    settings: GenerationSettings,
    llm: LocalLLM | None,
    on_token: TokenCallback | None,
    report: RetrievalReport,
    metrics: dict[str, object],
) -> Answer:
    prompt = build_prompt(query, retrieved, mode=mode, settings=settings)
    model = _default_llm() if llm is None else llm
    guard = MarkdownGuard()
    shown: list[str] = []

    def relay(piece: str) -> None:
        text = guard.feed(piece)
        if text:
            shown.append(text)
            _emit(on_token, text)

    generation_started = time.perf_counter()
    completion = model.complete(prompt, on_token=relay)
    metrics["generation_ms"] = round((time.perf_counter() - generation_started) * 1000, 1)
    verdict = judge(prompt, completion)
    tail = guard.finish() + guard.closing_fence() + footer(verdict, len(prompt.omitted))
    _emit(on_token, tail)
    return Answer(
        text="".join(shown) + tail,
        sources=list(verdict.sources),
        status=verdict.status,
        warnings=verdict.warnings,
        is_complete=verdict.complete,
        raw_text=completion.text,
        omitted=len(prompt.omitted),
        mode=mode,
        retrieval_mode=report.mode.value,
        model_digest=completion.model_digest,
    )


def _log(outcome: str, metrics: dict[str, object], started: float, **extra: object) -> None:
    logger.info(
        "generation.answer",
        extra={
            **metrics,
            "outcome": outcome,
            "total_ms": round((time.perf_counter() - started) * 1000, 1),
            **extra,
        },
    )


if __name__ == "__main__":  # python -m src.generation.answer: the Step 7 CLI
    from src.generation.cli import main

    raise SystemExit(main())

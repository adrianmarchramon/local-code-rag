"""Phase 5, Step 8 (B2/B4): the complete pipeline, end to end and hermetic.

A synthetic repository with distractors in a real temporary Chroma store, the fake embedder
and the fake LLM (``tests/synthetic_generation_repo.py``): no Ollama, no network, never the
corpus. Unlike the document's Step 8 test, nothing is skipped, and the assertions check the
citation, not only retrieval: the right file must be in the prompt *and* be the ``[n]`` the
answer cites, and a question without an answer must abstain.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator, Sequence
from pathlib import Path

import pytest
from fake_llm import FakeLLM, FakePartial, FakeReply
from llama_index.core import VectorStoreIndex
from llama_index.core.schema import BaseNode
from pydantic import BaseModel
from synthetic_generation_repo import (
    OMITTED,
    QUESTION,
    SMALL_BUDGET,
    TARGET,
    IndexedRepo,
    index_repo,
    n_of,
)

from src.errors import (
    ContextBudgetError,
    GenerationTimeoutError,
    InvalidQueryError,
    InvalidResponseError,
)
from src.generation import answer as answer_module
from src.generation.answer import Answer, Retriever, answer_question
from src.generation.render import ABSTAIN_NOTICE, NO_RESULTS_TEXT, WARNING_TEXTS, warning_text
from src.generation.types import AnswerMode, GenerationSettings, Prompt, TokenCallback
from src.generation.verdict import AnswerStatus, VerdictWarning
from src.indexing import build_index as build_index_module
from src.retrieval.filters import RetrievalFilter
from src.retrieval.retriever import RetrievalReport, retrieve_with_report

SENTINEL = "zqsentinelanswer6202"


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[IndexedRepo]:
    yield from index_repo(tmp_path, monkeypatch)


def _cite_target(prompt: Prompt) -> str:
    return f"It adds 273.15 to the value [{n_of(prompt, TARGET)}]."


def _ask(
    repo: IndexedRepo,
    llm: FakeLLM,
    question: str = QUESTION,
    *,
    mode: AnswerMode = AnswerMode.EXPLAIN,
    settings: GenerationSettings = SMALL_BUDGET,
    on_token: TokenCallback | None = None,
    retriever: Retriever | None = None,
) -> Answer:
    return answer_question(
        repo.loaded.index,
        repo.nodes,
        question,
        mode=mode,
        llm=llm,
        settings=settings,
        on_token=on_token,
        retriever=retriever,
    )


# --- the path that works ----------------------------------------------------------------------


def test_the_right_file_reaches_the_prompt_and_is_the_cited_source(repo: IndexedRepo) -> None:
    llm = FakeLLM([_cite_target])

    answer = _ask(repo, llm)

    (prompt,) = llm.prompts
    seen = [s.file_path for s in prompt.snippets]
    assert TARGET in seen
    assert len(seen) >= 3  # the distractors are in the prompt too
    assert answer.status is AnswerStatus.ANSWERED
    assert answer.is_complete
    assert answer.warnings == ()
    assert "273.15" in answer.text
    cited = [s["file_path"] for s in answer.sources if s["cited"]]
    assert cited == [TARGET]
    assert [s["n"] for s in answer.sources] == [s.n for s in prompt.snippets]
    assert f"`{TARGET}:1-3` (cited)" in answer.text
    assert answer.raw_text == _cite_target(prompt)
    assert answer.mode is AnswerMode.EXPLAIN
    assert answer.retrieval_mode == "vector"


def test_sources_are_what_the_model_saw_never_the_omitted(repo: IndexedRepo) -> None:
    report = retrieve_with_report(repo.loaded.index, repo.nodes, QUESTION)
    retrieved = {item.node.metadata["file_path"] for item in report.items}
    assert OMITTED in retrieved  # retrieved, but too large for the budget

    answer = _ask(repo, FakeLLM([_cite_target]))

    assert OMITTED not in {s["file_path"] for s in answer.sources}
    assert answer.omitted >= 1
    assert len(answer.sources) == len(report.items) - answer.omitted
    assert "Omitted by the context budget:" in answer.text


def test_no_results_abstain_without_touching_the_llm(
    repo: IndexedRepo, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_llm() -> None:
        raise AssertionError("the LLM must not be requested without results")

    monkeypatch.setattr(answer_module, "_default_llm", no_llm)
    nothing = RetrievalFilter(language="python", file_path="docs/notes.md")  # valid, empty
    pieces: list[str] = []

    answer = answer_question(
        repo.loaded.index, repo.nodes, QUESTION, filters=nothing, on_token=pieces.append
    )

    assert answer.status is AnswerStatus.ABSTAINED
    assert answer.text == NO_RESULTS_TEXT
    assert answer.sources == []
    assert answer.raw_text == ""
    assert "".join(pieces) == answer.text


def test_an_abstention_shows_the_notice_and_cites_nothing(repo: IndexedRepo) -> None:
    answer = _ask(repo, FakeLLM(["INSUFFICIENT_CONTEXT: the snippets do not show the database."]))

    assert answer.status is AnswerStatus.ABSTAINED
    assert answer.text.startswith(f"{ABSTAIN_NOTICE} the snippets do not show the database.")
    assert not any(s["cited"] for s in answer.sources)
    assert answer.raw_text.startswith("INSUFFICIENT_CONTEXT")
    assert answer.warnings == ()


@pytest.mark.parametrize(
    ("reply", "mode", "warning"),
    [
        (FakeReply("It adds 273.15 [1", "length"), AnswerMode.EXPLAIN, VerdictWarning.CUT),
        ("It adds 273.15 to the value.", AnswerMode.EXPLAIN, VerdictWarning.NO_CITATIONS),
        ("It adds 273.15 [1] [9].", AnswerMode.EXPLAIN, VerdictWarning.INVALID_CITATIONS),
        ("Like [1]:\n```python\ndef f(:\n```", AnswerMode.CODE, VerdictWarning.PYTHON_UNPARSABLE),
        ("Use the function in [1].", AnswerMode.CODE, VerdictWarning.NO_CODE_BLOCK),
        (
            "It adds 273.15 [1]. INSUFFICIENT_CONTEXT",
            AnswerMode.EXPLAIN,
            VerdictWarning.MISPLACED_MARKER,
        ),
    ],
)
def test_every_warning_is_visible_in_the_text(
    repo: IndexedRepo, reply: FakeReply | str, mode: AnswerMode, warning: VerdictWarning
) -> None:
    answer = _ask(repo, FakeLLM([reply]), mode=mode)

    assert warning in answer.warnings
    assert warning_text(warning, (9,)) in answer.text
    assert answer.is_complete is (warning is not VerdictWarning.CUT)


def test_a_cut_answer_is_never_complete_and_closes_its_fence(repo: IndexedRepo) -> None:
    answer = _ask(repo, FakeLLM([FakeReply("Like [1]:\n```python\ndef f():", "length")]))

    assert not answer.is_complete
    assert "def f():\n```\n\n\n---" in answer.text
    assert WARNING_TEXTS[VerdictWarning.CUT] in answer.text


# --- errors -------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "error",
    [
        GenerationTimeoutError("deadline"),
        ContextBudgetError("too large"),
        InvalidResponseError("invalid"),
    ],
)
def test_generation_errors_propagate_typed(repo: IndexedRepo, error: Exception) -> None:
    with pytest.raises(type(error)):
        _ask(repo, FakeLLM([error]))


def test_a_deadline_after_partial_text_is_an_error_not_an_answer(repo: IndexedRepo) -> None:
    pieces: list[str] = []

    with pytest.raises(GenerationTimeoutError):
        _ask(
            repo,
            FakeLLM([FakePartial("It adds 273.15", GenerationTimeoutError("total"))]),
            on_token=pieces.append,
        )

    assert "".join(pieces).startswith("It adds")


def test_no_snippet_fitting_is_41_before_the_model(repo: IndexedRepo) -> None:
    from dataclasses import replace

    llm = FakeLLM()

    with pytest.raises(ContextBudgetError, match="None of the"):
        _ask(repo, llm, settings=replace(SMALL_BUDGET, context_tokens=10))

    assert llm.calls == 0


@pytest.mark.parametrize(
    ("question", "error"),
    [("   ", InvalidQueryError), ("x" * 2001, ContextBudgetError)],
)
def test_bad_questions_fail_before_retrieval(
    repo: IndexedRepo, question: str, error: type[Exception]
) -> None:
    calls: list[str] = []

    def spy(
        index: VectorStoreIndex,
        nodes: Sequence[BaseNode],
        query: str,
        language: str | None = None,
        *,
        filters: RetrievalFilter | None = None,
    ) -> RetrievalReport:
        calls.append("retrieve")
        raise AssertionError("retrieval must not run")

    with pytest.raises(error):
        _ask(repo, FakeLLM(), question, retriever=spy)

    assert calls == []


def test_asking_never_builds_or_writes_the_index(
    repo: IndexedRepo, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("answering must never index")

    monkeypatch.setattr(build_index_module, "build_index", forbidden)
    monkeypatch.setattr(build_index_module, "build_index_with_report", forbidden)
    before = {p: p.stat().st_mtime_ns for p in (tmp_path / "vs").rglob("*") if p.is_file()}

    _ask(repo, FakeLLM([_cite_target]))

    after = {p: p.stat().st_mtime_ns for p in (tmp_path / "vs").rglob("*") if p.is_file()}
    assert after == before


# --- streaming, contracts and privacy ----------------------------------------------------------


@pytest.mark.parametrize(
    "reply",
    [
        "INSUFFICIENT_CONTEXT\nNot in the snippets.",
        "See ![x](https://example.invalid/a.png) and [1].",
        "[1]: https://example.invalid\nIt adds 273.15 [1].",
        FakeReply("Like [1]:\n```python\ndef f():", "length"),
    ],
)
def test_the_stream_adds_up_exactly_to_the_text(repo: IndexedRepo, reply: FakeReply | str) -> None:
    pieces: list[str] = []

    answer = _ask(repo, FakeLLM([reply]), on_token=pieces.append)

    assert "".join(pieces) == answer.text
    assert "![" not in answer.text.split("\n---\n")[0].replace("!\\[", "")


def test_sources_serialize_and_fit_the_phase6_model(repo: IndexedRepo) -> None:
    class Phase6Source(BaseModel):  # rag_phase6.md Step 3, verbatim
        file_path: str | None = None
        symbol: str | None = None
        start_line: int | None = None
        end_line: int | None = None
        score: float | None = None

    answer = _ask(repo, FakeLLM([_cite_target]))

    assert json.loads(json.dumps(answer.sources)) == answer.sources
    for source in answer.sources:
        model = Phase6Source.model_validate(source)  # as Source(**s): extras ignored
        assert set(model.model_dump()) == {
            "file_path",
            "symbol",
            "start_line",
            "end_line",
            "score",
        }  # n and cited are dropped silently, as the handoff warns


def test_the_document_contract_still_holds() -> None:
    answer = Answer("text", [])

    assert (answer.text, answer.sources, answer.status, answer.is_complete) == (
        "text",
        [],
        AnswerStatus.ANSWERED,
        True,
    )


def test_one_log_event_of_metadata_and_no_content_anywhere(
    repo: IndexedRepo, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    reply = f"It adds 273.15 {SENTINEL} [1]."

    answer = _ask(repo, FakeLLM([reply]), question=f"{QUESTION} {SENTINEL}")

    events = [r for r in caplog.records if r.getMessage() == "generation.answer"]
    assert len(events) == 1
    event = events[0].__dict__
    assert event["outcome"] == "answered"
    assert event["source_count"] == len(answer.sources)
    assert event["retrieval_mode"] == "vector"
    assert "generation_ms" in event
    assert all(SENTINEL not in json.dumps(r.__dict__, default=str) for r in caplog.records)
    assert SENTINEL not in repr(answer)

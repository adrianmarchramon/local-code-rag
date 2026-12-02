"""Integration (Phase 5, Step 8, B4): the whole pipeline with the real embedder and model.

``answer_question`` over a synthetic repository with distractors (the one of
``tests/synthetic_generation_repo.py``), indexed with the real embedder into a temporary
store: never the corpus, never the project's index. Two generations: an answerable question
(complete, the right file cited, the fact present) and one without an answer in the code
(abstention). Excluded from ``make test``; run with ``make test-integration``. Never skips;
if the model does not comply, the test fails (assertions are not loosened).
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator

import pytest
from llama_index.core.schema import BaseNode
from synthetic_generation_repo import FILES, TARGET

from src import config
from src.generation import llm as llm_module
from src.generation.answer import Answer, answer_question
from src.generation.verdict import AnswerStatus, VerdictWarning
from src.indexing.build_index import build_index_with_report
from src.indexing.embeddings import get_embedding_model
from src.indexing.loading import LoadResult, load_index_with_report
from src.indexing.vector_store import ChromaIndexStore
from src.ingestion.chunker import chunk_documents
from src.ingestion.loader import load_repository
from src.retrieval import retriever as retriever_module

pytestmark = pytest.mark.integration
RecordProperty = Callable[[str, object], None]  # the `record_property` fixture


@pytest.fixture(scope="module")
def indexed(
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[tuple[list[BaseNode], LoadResult]]:
    base = tmp_path_factory.mktemp("pipeline")
    root = base / "repo"
    for relative, text in FILES.items():
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        (root / relative).write_text(text, encoding="utf-8")
    rules = base / "rules"
    rules.write_text("", encoding="utf-8")
    build_index_with_report(
        root, ChromaIndexStore(base / "vs", "code"), get_embedding_model(), rules_file=rules
    )
    patch = pytest.MonkeyPatch()
    patch.setattr(config, "VECTOR_STORE_DIR", base / "vs")
    patch.setattr(config, "RETRIEVAL_MODE", "vector")
    retriever_module.reset()
    llm_module.reset()
    nodes = chunk_documents(load_repository(root, rules_file=rules))
    loaded = load_index_with_report(nodes, repo_path=root)
    try:
        yield nodes, loaded
    finally:
        loaded.close()
        retriever_module.reset()
        llm_module.reset()
        patch.undo()


def _ask(
    indexed: tuple[list[BaseNode], LoadResult],
    question: str,
    label: str,
    record_property: RecordProperty,
) -> Answer:
    nodes, loaded = indexed
    pieces: list[str] = []
    started = time.monotonic()
    answer = answer_question(loaded.index, nodes, question, on_token=pieces.append)
    record_property(f"{label}_seconds", round(time.monotonic() - started, 1))
    record_property(f"{label}_status", answer.status.value)
    record_property(f"{label}_warnings", [w.value for w in answer.warnings])
    record_property(f"{label}_complete", answer.is_complete)
    record_property(
        f"{label}_sources", [(s["n"], s["file_path"], s["cited"]) for s in answer.sources]
    )
    record_property(f"{label}_answer", answer.raw_text)  # synthetic data: shown to the owner
    assert "".join(pieces) == answer.text
    return answer


def test_an_answerable_question_cites_the_right_file(
    indexed: tuple[list[BaseNode], LoadResult], record_property: RecordProperty
) -> None:
    answer = _ask(
        indexed, "What does celsius_to_kelvin add to its argument?", "answerable", record_property
    )

    assert answer.status is AnswerStatus.ANSWERED
    assert answer.is_complete
    assert "273.15" in answer.raw_text
    assert TARGET in [s["file_path"] for s in answer.sources if s["cited"]]
    assert VerdictWarning.INVALID_CITATIONS not in answer.warnings
    assert answer.retrieval_mode == "vector"


def test_a_question_without_an_answer_in_the_code_abstains(
    indexed: tuple[list[BaseNode], LoadResult], record_property: RecordProperty
) -> None:
    answer = _ask(
        indexed, "Which database engine stores the ledger entries?", "no_answer", record_property
    )

    assert answer.status is AnswerStatus.ABSTAINED
    assert answer.is_complete
    assert not any(s["cited"] for s in answer.sources)

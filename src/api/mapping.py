"""Phase 6, Step 3: from Phase 5's :class:`~src.generation.answer.Answer` to the API's result.

Pure and explicit (no ``**dict``): every field of ``Answer`` and every key of its ``Source`` is
either mapped or excluded on purpose, and ``tests/test_api_contract.py`` fails when a later
phase adds one, so a new field can never be dropped in silence. ``raw_text`` (the model's text
before the guard) is excluded: only the guarded ``text`` is shown.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from src.api.schemas import AskResult, SourceOut

if TYPE_CHECKING:
    from src.generation.answer import Answer
    from src.generation.verdict import Source

# Answer field -> AskResult field
ANSWER_FIELDS: Final = {
    "text": "answer",
    "sources": "sources",
    "status": "status",
    "warnings": "warnings",
    "is_complete": "is_complete",
    "mode": "mode",
    "retrieval_mode": "retrieval_mode",
    "model_digest": "model_digest",
    "omitted": "omitted",
}
EXCLUDED_ANSWER_FIELDS: Final = frozenset({"raw_text"})
SOURCE_KEYS: Final = frozenset(
    {"n", "file_path", "symbol", "start_line", "end_line", "score", "cited"}
)


def to_source(source: Source) -> SourceOut:
    return SourceOut(
        n=source["n"],
        file_path=source["file_path"],
        symbol=source["symbol"],
        start_line=source["start_line"],
        end_line=source["end_line"],
        score=source["score"],
        cited=source["cited"],
    )


def to_response(answer: Answer) -> AskResult:
    return AskResult(
        answer=answer.text,
        sources=[to_source(s) for s in answer.sources],
        status=answer.status,
        warnings=[w.value for w in answer.warnings],
        is_complete=answer.is_complete,
        mode=answer.mode,
        retrieval_mode=answer.retrieval_mode,
        model_digest=answer.model_digest,
        omitted=answer.omitted,
    )

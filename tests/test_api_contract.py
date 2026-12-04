"""Phase 6, B1: the API contract cannot drift from Answer in silence and never echoes input."""

from __future__ import annotations

import dataclasses
import json
import typing

import pytest
from pydantic import TypeAdapter, ValidationError

from src.api.mapping import ANSWER_FIELDS, EXCLUDED_ANSWER_FIELDS, SOURCE_KEYS, to_response
from src.api.schemas import (
    AskEvent,
    AskRequest,
    AskResult,
    ErrorBody,
    FinalEvent,
    IndexRequest,
    InfoResponse,
    SourceOut,
    TokenEvent,
)
from src.generation.answer import Answer
from src.generation.types import AnswerMode
from src.generation.verdict import AnswerStatus, Source, VerdictWarning

SENTINEL = "SENTINEL_contract_41b"


def _answer() -> Answer:
    sources: list[Source] = [
        {
            "file_path": f"pkg/{SENTINEL}.py",
            "symbol": SENTINEL,
            "start_line": 3,
            "end_line": 9,
            "score": 0.75,
            "n": 1,
            "cited": True,
        },
        {
            "file_path": "pkg/other.py",
            "symbol": None,
            "start_line": 1,
            "end_line": 2,
            "score": None,
            "n": 2,
            "cited": False,
        },
    ]
    return Answer(
        text=f"It adds 1 [1]. {SENTINEL}",
        sources=sources,
        status=AnswerStatus.ANSWERED,
        warnings=(VerdictWarning.NO_CITATIONS, VerdictWarning.CUT),
        is_complete=False,
        raw_text=f"RAW-{SENTINEL}",
        omitted=1,
        mode=AnswerMode.CODE,
        retrieval_mode="vector",
        model_digest="e" * 64,
    )


def test_every_answer_field_is_mapped_or_excluded_on_purpose() -> None:
    fields = {f.name for f in dataclasses.fields(Answer)}

    assert fields == set(ANSWER_FIELDS) | EXCLUDED_ANSWER_FIELDS
    assert not set(ANSWER_FIELDS) & EXCLUDED_ANSWER_FIELDS
    assert set(AskResult.model_fields) == set(ANSWER_FIELDS.values())


def test_every_source_key_is_mapped() -> None:
    assert set(typing.get_type_hints(Source)) == SOURCE_KEYS == set(SourceOut.model_fields)


def test_to_response_maps_every_field_and_drops_raw_text() -> None:
    result = to_response(_answer())
    data = json.loads(result.model_dump_json())

    assert data == {
        "answer": f"It adds 1 [1]. {SENTINEL}",
        "sources": [
            {
                "n": 1,
                "file_path": f"pkg/{SENTINEL}.py",
                "symbol": SENTINEL,
                "start_line": 3,
                "end_line": 9,
                "score": 0.75,
                "cited": True,
            },
            {
                "n": 2,
                "file_path": "pkg/other.py",
                "symbol": None,
                "start_line": 1,
                "end_line": 2,
                "score": None,
                "cited": False,
            },
        ],
        "status": "answered",
        "warnings": ["no_citations", "cut"],
        "is_complete": False,
        "mode": "code",
        "retrieval_mode": "vector",
        "model_digest": "e" * 64,
        "omitted": 1,
    }
    assert "RAW-" not in result.model_dump_json()


def test_content_fields_stay_out_of_repr() -> None:
    result = to_response(_answer())
    request = AskRequest(question=SENTINEL, file_path=SENTINEL, directory=SENTINEL)

    assert SENTINEL not in repr(result)
    assert SENTINEL not in repr(request)
    assert SENTINEL not in repr(TokenEvent(text=SENTINEL))
    assert SENTINEL not in repr(IndexRequest(repo_path=SENTINEL))


@pytest.mark.parametrize(
    "body",
    [
        {"question": SENTINEL, "unknown": SENTINEL},
        {"question": SENTINEL, "mode": SENTINEL},
        {"question": 7},
        {"question": SENTINEL, "language": SENTINEL * 10},
    ],
)
def test_validation_errors_never_carry_the_input(body: dict[str, object]) -> None:
    with pytest.raises(ValidationError) as caught:
        AskRequest.model_validate(body)

    assert SENTINEL not in str(caught.value)
    assert SENTINEL not in repr(caught.value)


@pytest.mark.parametrize(
    "frozen",
    [
        "model",
        "top_k",
        "top_n",
        "retrieval_mode",
        "num_ctx",
        "seed",
        "temperature",
        "context_tokens",
        "num_predict",
        "timeout",
    ],
)
def test_no_frozen_parameter_is_accepted(frozen: str) -> None:
    with pytest.raises(ValidationError):
        AskRequest.model_validate({"question": "q", frozen: 1})


def test_the_request_defaults_to_explain_and_accepts_code() -> None:
    assert AskRequest(question="q").mode is AnswerMode.EXPLAIN
    assert AskRequest.model_validate({"question": "q", "mode": "code"}).mode is AnswerMode.CODE


def test_the_event_union_parses_each_event_by_its_name() -> None:
    adapter: TypeAdapter[AskEvent] = TypeAdapter(AskEvent)
    final = FinalEvent(result=to_response(_answer()))
    lines = [
        '{"event": "queued", "position": 2}',
        '{"event": "retrieving"}',
        '{"event": "generating"}',
        '{"event": "token", "text": "It"}',
        '{"event": "heartbeat", "elapsed_s": 10.0}',
        final.model_dump_json(),
        '{"event": "error", "status": 504, "error": '
        '{"code": "GENERATION_TIMEOUT", "exit_code": 40, "message": "m"}}',
    ]

    events = [adapter.validate_json(line) for line in lines]

    assert [e.event for e in events] == [
        "queued",
        "retrieving",
        "generating",
        "token",
        "heartbeat",
        "final",
        "error",
    ]
    assert events[5] == final
    with pytest.raises(ValidationError):
        adapter.validate_json('{"event": "unknown"}')


def test_info_and_error_bodies_forbid_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        ErrorBody.model_validate({"code": "X", "exit_code": None, "message": "m", "extra": 1})
    assert "max_question_chars" in InfoResponse.model_fields

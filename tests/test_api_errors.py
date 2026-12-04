"""Phase 6, B1: every ExitCode has its HTTP status and every error body is a fixed text."""

from __future__ import annotations

import pytest

from src.api.errors import (
    DEGRADING,
    EXIT_HTTP,
    MESSAGES,
    OWN_CODES,
    ApiError,
    RequestCancelledError,
    error_for,
    error_for_exit,
)
from src.errors import (
    ExternalNetworkAccessError,
    GenerationTimeoutError,
    IndexLockedError,
    InvalidQueryError,
    LocalStackError,
    StaleIndexError,
)
from src.indexing.build_index import ExitCode, exit_code_for

SENTINEL = "SENTINEL_err_6d1"

# The owner's approved table (F6-G1): editing EXIT_HTTP without editing this fails.
APPROVED = {
    0: 200, 1: 500, 2: 400, 10: 500, 11: 503, 12: 503, 13: 503, 14: 500, 20: 500, 21: 422,
    30: 409, 31: 500, 32: 503, 33: 503, 34: 503, 35: 503, 36: 503, 37: 500, 38: 500,
    40: 504, 41: 422, 42: 502,
}  # fmt: skip
OWN = {
    "INVALID_REQUEST": 400, "HOST_NOT_ALLOWED": 400, "ORIGIN_NOT_ALLOWED": 403,
    "INDEX_DISABLED": 403, "REPO_NOT_ALLOWED": 403, "INDEX_FORBIDDEN": 403, "NOT_FOUND": 404,
    "METHOD_NOT_ALLOWED": 405, "BODY_TOO_LARGE": 413, "QUEUE_FULL": 429, "INDEXING": 503,
    "DEGRADED": 503,
}  # fmt: skip


def test_every_exit_code_has_a_status_and_a_fixed_message() -> None:
    assert set(EXIT_HTTP) == set(ExitCode)
    assert {int(code): status for code, status in EXIT_HTTP.items()} == APPROVED
    for code in ExitCode:
        assert MESSAGES[code.name]


def test_own_codes_have_their_status_and_a_fixed_message() -> None:
    assert set(OWN_CODES) == set(OWN)
    for code, status in OWN.items():
        info = ApiError(code).info
        assert (info.code, info.status) == (code, status)
        assert info.body() == {"code": code, "exit_code": info.exit_code, "message": MESSAGES[code]}


def test_retry_after_and_degradation_are_where_the_owner_put_them() -> None:
    retry = {code.name for code in ExitCode if error_for_exit(code).retry_after}
    retry |= {code for code in OWN if ApiError(code).info.retry_after}

    assert retry == {"OLLAMA_UNAVAILABLE", "INDEX_LOCKED", "QUEUE_FULL", "INDEXING"}
    assert {code.name for code in DEGRADING} == {"EXTERNAL_NETWORK", "TELEMETRY_CONTROL"}
    assert error_for_exit(ExitCode.EXTERNAL_NETWORK).degrades is True
    assert error_for_exit(ExitCode.INDEX_STALE).degrades is False


@pytest.mark.parametrize(
    ("error", "code", "status"),
    [
        (InvalidQueryError(SENTINEL), "USAGE", 400),
        (StaleIndexError(SENTINEL), "INDEX_STALE", 503),
        (IndexLockedError(SENTINEL), "INDEX_LOCKED", 409),
        (GenerationTimeoutError(SENTINEL), "GENERATION_TIMEOUT", 504),
        (ExternalNetworkAccessError("connect", f"{SENTINEL}:80"), "EXTERNAL_NETWORK", 500),
    ],
)
def test_a_project_error_maps_without_its_message(
    error: LocalStackError, code: str, status: int
) -> None:
    info = error_for(error)

    assert (info.code, info.status, info.exit_code) == (code, status, int(exit_code_for(error)))
    assert SENTINEL not in repr(info.body())


def test_the_cancellation_is_a_local_stack_error_and_never_a_known_exit() -> None:
    error = RequestCancelledError()

    assert isinstance(error, LocalStackError)
    assert exit_code_for(error) is ExitCode.UNEXPECTED


def test_an_unknown_own_code_is_a_programming_error() -> None:
    with pytest.raises(ValueError, match="unknown"):
        ApiError("TEAPOT")

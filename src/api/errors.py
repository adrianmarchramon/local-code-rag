"""Phase 6, Step 4: every failure the API can return, with a fixed body (owner's F6-P7).

* :data:`EXIT_HTTP` maps every :class:`~src.indexing.build_index.ExitCode` to an HTTP status
  (a test fails if a member is added without a row). 14 and 37 also **degrade** the service:
  ``/ask`` answers 503 ``DEGRADED`` until it is restarted.
* The API's own codes (:class:`ApiError`): ``INVALID_REQUEST`` 400, ``HOST_NOT_ALLOWED`` 400,
  ``ORIGIN_NOT_ALLOWED`` 403, ``INDEX_DISABLED`` 403, ``REPO_NOT_ALLOWED`` 403,
  ``INDEX_FORBIDDEN`` 403, ``NOT_FOUND`` 404, ``METHOD_NOT_ALLOWED`` 405, ``BODY_TOO_LARGE`` 413,
  ``QUEUE_FULL`` 429, ``INDEXING`` 503 and ``DEGRADED`` 503.
* The body is always ``{code, exit_code, message}`` with a fixed English text: never the
  request, a path, a value or an exception's message. ``Retry-After`` goes with 429, 409 (index
  lock), 503 ``INDEXING`` and 503 for an unreachable Ollama (11).
* :class:`RequestCancelledError` stops a generation whose client went away: raised from
  ``on_token``, it closes the stream to Ollama (Ollama then stops); a ``LocalStackError``,
  because ``answer_question`` logs and re-raises that family only. It is never a response.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

from src.errors import LocalStackError
from src.indexing.build_index import ExitCode, exit_code_for

EXIT_HTTP: Final[dict[ExitCode, int]] = {
    ExitCode.OK: 200,
    ExitCode.UNEXPECTED: 500,
    ExitCode.USAGE: 400,
    ExitCode.CONFIGURATION: 500,
    ExitCode.OLLAMA_UNAVAILABLE: 503,
    ExitCode.MODEL_NOT_FOUND: 503,
    ExitCode.VERIFICATION_FAILED: 503,
    ExitCode.EXTERNAL_NETWORK: 500,
    ExitCode.INGESTION: 500,
    ExitCode.NO_DOCUMENTS: 422,
    ExitCode.INDEX_LOCKED: 409,
    ExitCode.INDEX_BUILD: 500,
    ExitCode.VECTOR_STORE: 503,
    ExitCode.INDEX_NOT_FOUND: 503,
    ExitCode.INDEX_INCOMPATIBLE: 503,
    ExitCode.INDEX_STALE: 503,
    ExitCode.RERANKER_UNAVAILABLE: 503,
    ExitCode.TELEMETRY_CONTROL: 500,
    ExitCode.RERANKER_INFERENCE: 500,
    ExitCode.GENERATION_TIMEOUT: 504,
    ExitCode.CONTEXT_BUDGET: 422,
    ExitCode.INVALID_RESPONSE: 502,
}
DEGRADING: Final = frozenset({ExitCode.EXTERNAL_NETWORK, ExitCode.TELEMETRY_CONTROL})
RETRY_AFTER_EXITS: Final = frozenset({ExitCode.OLLAMA_UNAVAILABLE, ExitCode.INDEX_LOCKED})

MESSAGES: Final[dict[str, str]] = {
    # ExitCode members (by name)
    "OK": "OK.",
    "UNEXPECTED": "An unexpected error occurred; the server log has its type.",
    "USAGE": (
        "The request is not valid: check the question, the mode, the language and the filters."
    ),
    "CONFIGURATION": "The service configuration is invalid; see the server log.",
    "OLLAMA_UNAVAILABLE": "The local model server is not reachable; retry later.",
    "MODEL_NOT_FOUND": "The configured local model is not available; run `make models`.",
    "VERIFICATION_FAILED": "A local model failed its verification; see the server log.",
    "EXTERNAL_NETWORK": (
        "A connection outside this machine was blocked; the service is degraded until it is "
        "restarted."
    ),
    "INGESTION": "The repository could not be read for indexing.",
    "NO_DOCUMENTS": "The repository has no indexable files.",
    "INDEX_LOCKED": "Another operation holds the index; retry later.",
    "INDEX_BUILD": "Building the index failed.",
    "VECTOR_STORE": "The vector store is unusable; see the server log.",
    "INDEX_NOT_FOUND": "No index exists; build it with `make index`.",
    "INDEX_INCOMPATIBLE": "The index does not match the embedding model; rebuild it.",
    "INDEX_STALE": (
        "The index no longer matches the repository or was replaced; restart the service "
        "(after `make index` if the repository changed)."
    ),
    "RERANKER_UNAVAILABLE": "The reranker is unavailable.",
    "TELEMETRY_CONTROL": (
        "A telemetry control failed; the service is degraded until it is restarted."
    ),
    "RERANKER_INFERENCE": "The reranker failed.",
    "GENERATION_TIMEOUT": (
        "The local model did not finish in time; a partial answer is never returned as an answer."
    ),
    "CONTEXT_BUDGET": "The question is too long, or no snippet fits the context.",
    "INVALID_RESPONSE": "The local model returned an invalid response.",
    # The API's own codes
    "INVALID_REQUEST": "The request body is not valid JSON for this endpoint.",
    "HOST_NOT_ALLOWED": "The Host header is not allowed.",
    "ORIGIN_NOT_ALLOWED": "Cross-origin requests are not allowed.",
    "INDEX_DISABLED": "Indexing through the API is disabled (API_ENABLE_INDEX).",
    "REPO_NOT_ALLOWED": "Only the configured repository can be indexed.",
    "INDEX_FORBIDDEN": "The index token is missing or wrong.",
    "NOT_FOUND": "Not found.",
    "METHOD_NOT_ALLOWED": "Method not allowed.",
    "BODY_TOO_LARGE": "The request body is too large.",
    "QUEUE_FULL": "The service is busy and its queue is full; retry later.",
    "INDEXING": "The index is being rebuilt; retry later.",
    "DEGRADED": "The service is degraded after a blocked connection; restart it.",
}

_OWN: Final[dict[str, tuple[int, int | None, bool]]] = {
    # code: (HTTP status, exit code or None, Retry-After)
    "INVALID_REQUEST": (400, int(ExitCode.USAGE), False),
    "HOST_NOT_ALLOWED": (400, None, False),
    "ORIGIN_NOT_ALLOWED": (403, None, False),
    "INDEX_DISABLED": (403, None, False),
    "REPO_NOT_ALLOWED": (403, None, False),
    "INDEX_FORBIDDEN": (403, None, False),
    "NOT_FOUND": (404, None, False),
    "METHOD_NOT_ALLOWED": (405, None, False),
    "BODY_TOO_LARGE": (413, None, False),
    "QUEUE_FULL": (429, None, True),
    "INDEXING": (503, None, True),
    "DEGRADED": (503, None, False),
}
OWN_CODES: Final = frozenset(_OWN)


@dataclass(frozen=True, slots=True)
class ErrorInfo:
    """What the client receives: status, ``{code, exit_code, message}`` and ``Retry-After``."""

    code: str
    status: int
    exit_code: int | None
    retry_after: bool = False
    degrades: bool = False

    @property
    def message(self) -> str:
        return MESSAGES[self.code]

    def body(self) -> dict[str, object]:
        return {"code": self.code, "exit_code": self.exit_code, "message": self.message}


class ApiError(Exception):
    """One of the API's own failures (see :data:`OWN_CODES`)."""

    def __init__(self, code: str) -> None:
        if code not in _OWN:
            raise ValueError("unknown API error code")
        status, exit_code, retry = _OWN[code]
        self.info = ErrorInfo(code, status, exit_code, retry)
        super().__init__(code)


class RequestCancelledError(LocalStackError):
    """The client went away: the generation is stopped at its next piece (never a response)."""

    def __init__(self) -> None:
        super().__init__("the client disconnected; the generation was stopped")


def error_for_exit(code: ExitCode) -> ErrorInfo:
    return ErrorInfo(
        code=code.name,
        status=EXIT_HTTP[code],
        exit_code=int(code),
        retry_after=code in RETRY_AFTER_EXITS,
        degrades=code in DEGRADING,
    )


def error_for(error: LocalStackError) -> ErrorInfo:
    """The fixed error for a typed project failure (its message is never used)."""
    return error_for_exit(exit_code_for(error))

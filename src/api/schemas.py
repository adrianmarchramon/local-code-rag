"""Phase 6, Step 3: the API's contracts (Pydantic v2), owner's F6-P2.

Every model forbids unknown fields (``extra="forbid"``), never echoes its input in a validation
error (``hide_input_in_errors=True``) and hides content fields from ``repr`` (the question, the
answer, paths and symbols). No model accepts a parameter of the frozen Phase 5 configuration.

``POST /ask`` streams NDJSON: one :data:`AskEvent` per line. ``queued`` comes first (``position``
counts the requests ahead; 0 means it starts now) and is repeated when the position changes;
``retrieving`` and ``generating`` mark the stages; ``token`` carries a piece of the answer as it
will be shown (already guarded by Phase 5; the pieces add up exactly to ``answer``);
``heartbeat`` keeps a silent stream alive; ``final`` carries the complete :class:`AskResult`,
which is authoritative; ``error`` carries a failure after the first byte, with the HTTP status
it would have had. A stream that ends without ``final`` or ``error`` is incomplete.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from src.generation.types import AnswerMode
from src.generation.verdict import AnswerStatus


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True, frozen=True)


# --- POST /ask -----------------------------------------------------------------------------------


class AskRequest(_Model):
    question: str = Field(
        repr=False, description="A question about the indexed code (never logged)."
    )
    language: str | None = Field(
        default=None,
        max_length=64,
        description="Only snippets of this code language label (not the answer's language).",
    )
    mode: AnswerMode = Field(
        default=AnswerMode.EXPLAIN, description="explain, or code (experimental)."
    )
    file_path: str | None = Field(
        default=None, repr=False, max_length=1024, description="Only this indexed file."
    )
    directory: str | None = Field(
        default=None, repr=False, max_length=1024, description="Only this indexed directory."
    )


class SourceOut(_Model):
    n: int = Field(description="The [n] the model saw.")
    file_path: str = Field(repr=False)
    symbol: str | None = Field(repr=False)
    start_line: int
    end_line: int
    score: float | None
    cited: bool = Field(description="Whether the answer cites [n].")


class AskResult(_Model):
    answer: str = Field(repr=False, description="The answer as shown (guarded text + footer).")
    sources: list[SourceOut] = Field(repr=False)
    status: AnswerStatus
    warnings: list[str]
    is_complete: bool
    mode: AnswerMode
    retrieval_mode: str | None
    model_digest: str | None
    omitted: int = Field(description="Retrieved snippets the context budget left out.")


class ErrorBody(_Model):
    code: str
    exit_code: int | None
    message: str


class QueuedEvent(_Model):
    event: Literal["queued"] = "queued"
    position: int


class RetrievingEvent(_Model):
    event: Literal["retrieving"] = "retrieving"


class GeneratingEvent(_Model):
    event: Literal["generating"] = "generating"


class TokenEvent(_Model):
    event: Literal["token"] = "token"
    text: str = Field(repr=False)


class HeartbeatEvent(_Model):
    event: Literal["heartbeat"] = "heartbeat"
    elapsed_s: float


class FinalEvent(_Model):
    event: Literal["final"] = "final"
    result: AskResult


class ErrorEvent(_Model):
    event: Literal["error"] = "error"
    status: int
    error: ErrorBody


AskEvent = Annotated[
    QueuedEvent
    | RetrievingEvent
    | GeneratingEvent
    | TokenEvent
    | HeartbeatEvent
    | FinalEvent
    | ErrorEvent,
    Field(discriminator="event"),
]


# --- GET /health, GET /info ----------------------------------------------------------------------


class HealthResponse(_Model):
    status: Literal["ok", "indexing", "degraded"]
    index_loaded: bool
    index_current: bool


class Deadlines(_Model):
    first_token_s: float
    total_s: float


class IndexInfo(_Model):
    generation: str = Field(description="The loaded index generation (short).")
    nodes: int
    current: bool


class InfoResponse(_Model):
    max_question_chars: int
    modes: list[AnswerMode]
    languages: list[str]
    deadlines: dict[AnswerMode, Deadlines]
    model: str
    model_digest: str | None
    embedder_digest: str | None
    retrieval_mode: str
    index: IndexInfo
    queue_capacity: int
    heartbeat_s: float
    index_enabled: bool


# --- POST /index ---------------------------------------------------------------------------------


class IndexRequest(_Model):
    repo_path: str | None = Field(
        default=None,
        repr=False,
        max_length=4096,
        description="Must resolve to the configured repository (REPO_PATH); omit it to use it.",
    )


class IndexResponse(_Model):
    indexed_files: int
    chunks: int
    generation: str
    new_generation: bool
    message: str

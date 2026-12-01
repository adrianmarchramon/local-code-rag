"""Phase 5, Steps 1-5: the generation types, free of LlamaIndex types (owner's P2).

* :class:`AnswerMode` (``explain`` | ``code``) and its limits live in **one** place,
  :class:`GenerationSettings`, read from :mod:`src.config` (P1, G1).
* :class:`Prompt` is what ``build_prompt()`` returns and the only thing the LLM accepts:
  rules (``system``) and data (``user``) stay apart, so Phase 7's
  ``get_llm().complete(build_prompt(...))`` measures exactly the product.
* :class:`Completion` is what ``complete()`` returns; ``str()`` gives the model's text as is.
* :class:`LocalLLM` is the small protocol the rest depends on (the real client and the
  test fake both satisfy it).

Every field that can hold content (prompt text, the answer, corpus paths and symbols) is
excluded from ``repr``, so a ``repr`` in a log line or a traceback cannot leak it.
"""

from __future__ import annotations

import enum
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Final, Protocol

DONE_STOP: Final = "stop"  # the model finished: the only complete answer (P3)
DONE_LENGTH: Final = "length"  # cut by num_predict or a full context: delivered with a warning


class AnswerMode(enum.StrEnum):
    """What the answer is for (owner's P6): explaining code, or generating new code."""

    EXPLAIN = "explain"
    CODE = "code"


@dataclass(frozen=True, slots=True)
class ModeLimits:
    """Output size and deadlines of one mode (seconds)."""

    num_predict: int
    first_token_timeout_s: float
    total_timeout_s: float


@dataclass(frozen=True, slots=True)
class GenerationSettings:
    """Everything that shapes a generation request, from :mod:`src.config` (validated there)."""

    model: str
    num_ctx: int
    seed: int
    context_tokens: int  # the snippet block budget (owner's G2)
    chars_per_token: float
    max_question_chars: int
    explain: ModeLimits
    code: ModeLimits

    def limits(self, mode: AnswerMode) -> ModeLimits:
        return self.code if mode is AnswerMode.CODE else self.explain

    @classmethod
    def from_config(cls) -> GenerationSettings:
        from src import config

        return cls(
            model=config.CODE_MODEL,
            num_ctx=config.LLM_CONTEXT_WINDOW,
            seed=config.GENERATION_SEED,
            context_tokens=config.GENERATION_CONTEXT_TOKENS,
            chars_per_token=config.GENERATION_CHARS_PER_TOKEN,
            max_question_chars=config.MAX_QUESTION_CHARS,
            explain=ModeLimits(
                config.NUM_PREDICT_EXPLAIN,
                config.FIRST_TOKEN_TIMEOUT_EXPLAIN,
                config.GENERATION_TIMEOUT_EXPLAIN,
            ),
            code=ModeLimits(
                config.NUM_PREDICT_CODE,
                config.FIRST_TOKEN_TIMEOUT_CODE,
                config.GENERATION_TIMEOUT_CODE,
            ),
        )


@dataclass(frozen=True, slots=True)
class SnippetRef:
    """One snippet the model sees as ``[n]`` (``n`` is 1-based and contiguous)."""

    n: int
    node_id: str
    file_path: str = field(repr=False)
    symbol: str | None = field(repr=False)
    start_line: int
    end_line: int
    score: float | None
    estimated_tokens: int

    @property
    def reference(self) -> str:
        """``file_path:start-end``, the citation the code renders for ``[n]`` (P7)."""
        return f"{self.file_path}:{self.start_line}-{self.end_line}"


@dataclass(frozen=True, slots=True)
class OmittedSnippet:
    """A retrieved chunk left out by the budget (owner's G3, G4); never shown to the model."""

    rank: int  # 1-based position in the retrieved list
    node_id: str
    estimated_tokens: int


@dataclass(frozen=True, slots=True)
class Prompt:
    """The rules and the delimited data for one question; the only input of the LLM."""

    system: str = field(repr=False)
    user: str = field(repr=False)
    mode: AnswerMode
    snippets: tuple[SnippetRef, ...]
    omitted: tuple[OmittedSnippet, ...]
    estimated_tokens: int  # the snippet block, as budgeted (owner's G2)
    neutralized: int = 0  # special-token look-alikes rewritten in the data (D8)


@dataclass(frozen=True, slots=True)
class Completion:
    """The model's answer and Ollama's own counters (durations in nanoseconds)."""

    text: str = field(repr=False)
    done_reason: str
    model: str
    model_digest: str | None
    prompt_eval_count: int | None
    prompt_eval_cached_count: int | None
    eval_count: int | None
    total_duration_ns: int | None
    load_duration_ns: int | None
    prompt_eval_duration_ns: int | None
    eval_duration_ns: int | None
    first_token_ms: float | None

    def __str__(self) -> str:
        return self.text

    @property
    def is_complete(self) -> bool:
        """Only ``done_reason == "stop"`` is a complete answer (owner's P3)."""
        return self.done_reason == DONE_STOP


TokenCallback = Callable[[str], None]


class LocalLLM(Protocol):
    """The project's LLM: one prompt in, one completion out, optionally streamed."""

    def complete(self, prompt: Prompt, *, on_token: TokenCallback | None = None) -> Completion:
        """Generate for ``prompt``; ``on_token`` receives each text fragment as it arrives."""
        ...

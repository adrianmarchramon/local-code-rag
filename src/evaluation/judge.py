"""Phase 7, Steps 2 and 4 (B2): the local RAGAS judge, without ``ragas``.

The judge is the frozen code model itself (owner's F7-P2: ``qwen2.5-coder-7b-rag``, digest
``e8af2b09``), asked for one JSON object that follows a JSON schema (Ollama's structured
output, ``format``). It goes through the project's hardened streaming client
(:class:`src.ollama_client.OllamaStreamClient`): loopback only, ``trust_env=False``, no
redirects, ``truncate:false`` and ``shift:false`` (a prompt that does not fit is refused, exit
41, never cut), and a first-token and a total deadline enforced by a watchdog.

* :class:`JudgeConfig`: model, expected digest prefix, ``num_ctx`` (16384, the generation's: no
  reload between the stages), ``temperature`` 0 (fixed by the client), seed (42 by default, a
  parameter for the judge-noise probe), output cap and deadlines.
* :class:`LocalJudge`: :meth:`~LocalJudge.verify` checks that the model is local, sized as
  configured and has the expected digest (fail closed); :meth:`~LocalJudge.complete_json`
  makes one call and returns the validated value, or raises a typed error. Nothing is retried:
  with temperature 0 and a fixed seed a retry repeats the failure.
* :class:`JudgeCallLog`: one :class:`JudgeCall` per call (outcome, seconds, sizes and counts,
  never text). The harness reads it after each metric to explain every NaN.

Outcomes: ``ok``; ``timeout`` (:class:`JudgeTimeoutError`, 40); ``invalid_json``, ``schema`` and
``cut`` (:class:`JudgeOutputError`, 42); ``unavailable`` (:class:`JudgeUnavailableError`, 11: the
evaluation stops and stays resumable). A prompt over the window raises ``ContextBudgetError``
(41) and stops the evaluation: it means the configuration is wrong, not that one answer is bad.
"""

from __future__ import annotations

import dataclasses
import enum
import json
import logging
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Final, TypeVar

from src.errors import (
    GenerationTimeoutError,
    InvalidResponseError,
    JudgeModelMismatchError,
    JudgeOutputError,
    JudgeTimeoutError,
    JudgeUnavailableError,
    OllamaUnavailableError,
)
from src.generation.types import GenerationSettings
from src.ollama_client import OllamaClient, StreamingGenerator, StreamRequest

logger = logging.getLogger(__name__)
_COMPONENT: Final = "evaluation"
T = TypeVar("T")

JUDGE_SYSTEM: Final = (
    "You are a strict evaluator. Answer with a single JSON object that follows the JSON "
    "schema you are given, and nothing else."
)
EXPECTED_DIGEST_PREFIX: Final = "e8af2b09"  # qwen2.5-coder-7b-rag, the frozen code model
# Values [E] (docs/decisions.md section 21): the largest judge prompt measured with ragas 0.4.4
# (context recall with 8 snippets of the p50 size of 17.7: about 3,700 tokens) at the slow
# prompt evaluation of 17.7 (6.8 tok/s) is about 550 s; first token 1.2 times that. The total
# is the largest generation deadline. Revisited with the speeds of the real-model integration.
DEFAULT_NUM_PREDICT: Final = 1024
DEFAULT_FIRST_TOKEN_TIMEOUT_S: Final = 660.0
DEFAULT_TOTAL_TIMEOUT_S: Final = 900.0


class JudgeOutcome(enum.StrEnum):
    OK = "ok"
    TIMEOUT = "timeout"
    INVALID_JSON = "invalid_json"
    SCHEMA = "schema"
    CUT = "cut"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True, slots=True)
class JudgeConfig:
    """Everything that shapes a judge call (part of every record and of the resume header)."""

    model: str
    expected_digest_prefix: str
    num_ctx: int
    seed: int
    num_predict: int
    first_token_timeout_s: float
    total_timeout_s: float

    def __post_init__(self) -> None:
        if not 0 < self.first_token_timeout_s <= self.total_timeout_s:
            raise ValueError("judge deadlines must satisfy 0 < first token <= total")
        if self.num_predict <= 0 or self.num_ctx <= 0:
            raise ValueError("num_predict and num_ctx must be positive")

    @classmethod
    def default(cls, settings: GenerationSettings, *, seed: int | None = None) -> JudgeConfig:
        """The frozen code model as the judge, with the generation's window (no reload)."""
        return cls(
            model=settings.model,
            expected_digest_prefix=EXPECTED_DIGEST_PREFIX,
            num_ctx=settings.num_ctx,
            seed=settings.seed if seed is None else seed,
            num_predict=DEFAULT_NUM_PREDICT,
            first_token_timeout_s=DEFAULT_FIRST_TOKEN_TIMEOUT_S,
            total_timeout_s=DEFAULT_TOTAL_TIMEOUT_S,
        )

    def to_dict(self) -> dict[str, object]:
        return {**dataclasses.asdict(self), "temperature": 0, "system_chars": len(JUDGE_SYSTEM)}


@dataclass(frozen=True, slots=True)
class JudgeCall:
    """One judge call: numbers only."""

    outcome: JudgeOutcome
    seconds: float
    prompt_chars: int
    prompt_eval_count: int | None = None
    eval_count: int | None = None


class JudgeCallLog:
    """Every call of one evaluation, in order (no text)."""

    def __init__(self) -> None:
        self._calls: list[JudgeCall] = []

    def record(self, call: JudgeCall) -> None:
        self._calls.append(call)

    def mark(self) -> int:
        return len(self._calls)

    def since(self, mark: int) -> tuple[JudgeCall, ...]:
        return tuple(self._calls[mark:])

    def counts(self) -> dict[str, int]:
        out = {outcome.value: 0 for outcome in JudgeOutcome}
        for call in self._calls:
            out[call.outcome.value] += 1
        return out


class LocalJudge:
    """The judge over the hardened streaming client (see the module docstring)."""

    def __init__(
        self,
        config: JudgeConfig,
        *,
        stream: StreamingGenerator,
        client: OllamaClient,
        log: JudgeCallLog | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.config = config
        self._stream = stream
        self._client = client
        self.log = JudgeCallLog() if log is None else log
        self._clock = clock
        self.digest: str | None = None

    def verify(self) -> str:
        """The judge model's digest, after checking it is local, sized and the expected one."""
        from src.generation.llm import verify_model

        sized = dataclasses.replace(
            GenerationSettings.from_config(), model=self.config.model, num_ctx=self.config.num_ctx
        )
        digest = verify_model(self._client, sized)
        if not digest.startswith(self.config.expected_digest_prefix):
            raise JudgeModelMismatchError(
                f"the judge model's digest starts {digest[:8]}, not the configured "
                f"{self.config.expected_digest_prefix}"
            )
        self.digest = digest
        return digest

    def complete_json(
        self, prompt: str, schema: Mapping[str, Any], validate: Callable[[str], T]
    ) -> T:
        """One call: JSON that follows ``schema``, validated by ``validate`` (a ``ValueError``
        from it is a schema violation). Raises a typed error; never retries."""
        request = StreamRequest(
            self.config.model,
            JUDGE_SYSTEM,
            prompt,
            self.config.num_ctx,
            self.config.seed,
            self.config.num_predict,
            format=schema,
        )
        started = self._clock()

        def done(
            outcome: JudgeOutcome, counts: tuple[int | None, int | None] = (None, None)
        ) -> None:
            call = JudgeCall(outcome, round(self._clock() - started, 3), len(prompt), *counts)
            self.log.record(call)
            logger.info(
                "judge.call",
                extra={
                    "component": _COMPONENT,
                    "outcome": outcome.value,
                    "seconds": call.seconds,
                    "prompt_chars": call.prompt_chars,
                    "prompt_eval_count": counts[0],
                    "eval_count": counts[1],
                },
            )

        try:
            result = self._stream.generate_stream(
                request,
                first_token_timeout=self.config.first_token_timeout_s,
                total_timeout=self.config.total_timeout_s,
            )
        except GenerationTimeoutError:
            done(JudgeOutcome.TIMEOUT)
            raise JudgeTimeoutError("the judge did not answer within its deadlines") from None
        except OllamaUnavailableError:
            done(JudgeOutcome.UNAVAILABLE)
            raise JudgeUnavailableError("the judge's Ollama server is unavailable") from None
        except InvalidResponseError:
            done(JudgeOutcome.INVALID_JSON)
            raise JudgeOutputError(JudgeOutcome.INVALID_JSON.value) from None
        counts = (result.prompt_eval_count, result.eval_count)
        if result.done_reason != "stop":
            done(JudgeOutcome.CUT, counts)
            raise JudgeOutputError(JudgeOutcome.CUT.value)
        try:
            json.loads(result.text)
        except json.JSONDecodeError:
            done(JudgeOutcome.INVALID_JSON, counts)
            raise JudgeOutputError(JudgeOutcome.INVALID_JSON.value) from None
        try:
            value = validate(result.text)
        except ValueError:
            done(JudgeOutcome.SCHEMA, counts)
            raise JudgeOutputError(JudgeOutcome.SCHEMA.value) from None
        done(JudgeOutcome.OK, counts)
        return value


def build_judge(
    config: JudgeConfig,
    *,
    stream: StreamingGenerator | None = None,
    client: OllamaClient | None = None,
) -> LocalJudge:
    """The judge on the configured loopback Ollama (both clients injectable for tests)."""
    from src import config as settings
    from src.ollama_client import OllamaHttpClient, OllamaStreamClient

    return LocalJudge(
        config,
        stream=OllamaStreamClient(settings.OLLAMA_BASE_URL) if stream is None else stream,
        client=(
            OllamaHttpClient(settings.OLLAMA_BASE_URL, settings.REQUEST_TIMEOUT)
            if client is None
            else client
        ),
    )

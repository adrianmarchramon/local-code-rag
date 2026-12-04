"""Phase 7, B2: the local judge over the hardened streaming client (no ragas, no Ollama).

A mock transport plays Ollama; server text carries a sentinel that must never reach an
exception message or a log. Error mapping is checked with a fake streaming generator.
"""

from __future__ import annotations

import dataclasses
import io
import json
import logging
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import httpx
import pytest
from fake_ollama import FakeOllama

from src.errors import (
    ConfigurationError,
    ContextBudgetError,
    GenerationTimeoutError,
    InvalidResponseError,
    JudgeModelMismatchError,
    JudgeOutputError,
    JudgeTimeoutError,
    JudgeUnavailableError,
    OllamaUnavailableError,
    VerificationError,
)
from src.evaluation.judge import (
    JUDGE_SYSTEM,
    JudgeCallLog,
    JudgeConfig,
    JudgeOutcome,
    LocalJudge,
    build_judge,
)
from src.generation.types import GenerationSettings
from src.indexing.build_index import ExitCode, exit_code_for
from src.logging_config import configure_logging
from src.ollama_client import (
    GENERATE_PATH,
    EmbeddingResult,
    Generation,
    LocalModel,
    ModelInfo,
    OllamaHttpClient,
    OllamaStreamClient,
    StreamRequest,
    StreamResult,
)

BASE = "http://localhost:11434"
SENTINEL = "SENTINEL_judge_4e9"
SCHEMA = {"type": "object", "properties": {"verdict": {"type": "integer"}}, "required": ["verdict"]}
DIGEST = "e8af2b09" + "0" * 56
FINAL = {"done": True, "done_reason": "stop", "prompt_eval_count": 50, "eval_count": 5}


def _config(**changes: Any) -> JudgeConfig:
    return dataclasses.replace(JudgeConfig.default(GenerationSettings.from_config()), **changes)


def _verdict(text: str) -> int:
    value = json.loads(text)
    if not isinstance(value, dict) or not isinstance(value.get("verdict"), int):
        raise ValueError("schema")
    return int(value["verdict"])


class FakeClient:
    """The non-streaming client the judge uses to verify the model."""

    def __init__(self, digest: str = DIGEST, size: int = 4_680_000_000, num_ctx: int = 16384):
        self.digest, self.size, self.num_ctx = digest, size, num_ctx

    def list_models(self) -> list[LocalModel]:
        return [LocalModel("qwen2.5-coder-7b-rag:latest", self.digest, self.size)]

    def show(self, model: str) -> ModelInfo:
        return dataclasses.replace(_info(), num_ctx=self.num_ctx)

    def generate(
        self,
        model: str,
        prompt: str,
        options: Mapping[str, Any],
        keep_alive: float | str | None = None,
    ) -> Generation:
        raise AssertionError("the judge never uses the non-streaming generate")

    def embed(self, model: str, inputs: Sequence[str]) -> EmbeddingResult:
        raise AssertionError("the judge never embeds")


def _info() -> ModelInfo:
    return ModelInfo("qwen2", 32768, 3584, 16384, None, ("completion",))


class FakeStream:
    """A StreamingGenerator that returns a canned result or raises."""

    def __init__(self, outcome: StreamResult | Exception) -> None:
        self.outcome = outcome
        self.requests: list[StreamRequest] = []

    def generate_stream(
        self,
        request: StreamRequest,
        *,
        first_token_timeout: float,
        total_timeout: float,
        on_token: Callable[[str], None] | None = None,
    ) -> StreamResult:
        self.requests.append(request)
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


def _result(text: str, done_reason: str = "stop") -> StreamResult:
    return StreamResult(text, done_reason, 50, 0, 5, None, None, None, None, 12.0)


def _judge(stream: object) -> LocalJudge:
    return LocalJudge(_config(), stream=stream, client=FakeClient())  # type: ignore[arg-type]


def test_the_request_is_the_hardened_generation_request_plus_a_schema() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        body = b"".join(
            json.dumps(o).encode() + b"\n"
            for o in ({"response": '{"verdict":'}, {"response": " 1}"}, FINAL)
        )
        return httpx.Response(200, content=body)

    stream = OllamaStreamClient(BASE, transport=httpx.MockTransport(handler))
    judge = LocalJudge(_config(), stream=stream, client=FakeClient())

    assert judge.complete_json(f"{SENTINEL} prompt", SCHEMA, _verdict) == 1
    (request,) = seen
    assert (request.method, request.url.path) == ("POST", GENERATE_PATH)
    assert json.loads(request.content) == {
        "model": "qwen2.5-coder-7b-rag",
        "system": JUDGE_SYSTEM,
        "prompt": f"{SENTINEL} prompt",
        "stream": True,
        "options": {"num_ctx": 16384, "temperature": 0, "seed": 42, "num_predict": 1024},
        "truncate": False,
        "shift": False,
        "format": SCHEMA,
    }
    assert judge.log.counts()["ok"] == 1


def test_without_a_schema_the_generation_payload_is_byte_for_byte_unchanged() -> None:
    request = StreamRequest("code-model", "rules", "data and question", 16384, 42, 640)
    independent = {
        "model": "code-model",
        "system": "rules",
        "prompt": "data and question",
        "stream": True,
        "options": {"num_ctx": 16384, "temperature": 0, "seed": 42, "num_predict": 640},
        "truncate": False,
        "shift": False,
    }

    assert json.dumps(request.payload()) == json.dumps(independent)
    assert "format" not in repr(request)


@pytest.mark.parametrize(
    ("result", "kind"),
    [
        (_result(f"{SENTINEL} not json"), "invalid_json"),
        (_result(json.dumps({"verdict": SENTINEL})), "schema"),
        (_result('{"verdict": 1', done_reason="length"), "cut"),
    ],
)
def test_unusable_answers_are_typed_and_never_quote_the_judge(
    result: StreamResult, kind: str
) -> None:
    judge = _judge(FakeStream(result))

    with pytest.raises(JudgeOutputError) as caught:
        judge.complete_json("prompt", SCHEMA, _verdict)

    assert caught.value.kind == kind
    assert exit_code_for(caught.value) is ExitCode.INVALID_RESPONSE
    for shown in (str(caught.value), repr(caught.value), str(caught.value.__cause__)):
        assert SENTINEL not in shown
    assert judge.log.counts()[kind] == 1


@pytest.mark.parametrize(
    ("error", "expected", "code", "outcome"),
    [
        (
            GenerationTimeoutError("deadline"),
            JudgeTimeoutError,
            ExitCode.GENERATION_TIMEOUT,
            "timeout",
        ),
        (
            OllamaUnavailableError("down"),
            JudgeUnavailableError,
            ExitCode.OLLAMA_UNAVAILABLE,
            "unavailable",
        ),
        (
            InvalidResponseError("bad stream"),
            JudgeOutputError,
            ExitCode.INVALID_RESPONSE,
            "invalid_json",
        ),
    ],
)
def test_client_errors_become_judge_errors_with_known_exit_codes(
    error: Exception, expected: type[Exception], code: ExitCode, outcome: str
) -> None:
    judge = _judge(FakeStream(error))

    with pytest.raises(expected) as caught:
        judge.complete_json("prompt", SCHEMA, _verdict)

    assert exit_code_for(caught.value) is code  # type: ignore[arg-type]
    assert judge.log.counts()[outcome] == 1


def test_a_prompt_over_the_window_stops_the_evaluation_unchanged() -> None:
    judge = _judge(FakeStream(ContextBudgetError("too long")))

    with pytest.raises(ContextBudgetError):
        judge.complete_json("prompt", SCHEMA, _verdict)


def test_a_refused_connection_is_judge_unavailable() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    stream = OllamaStreamClient(BASE, transport=httpx.MockTransport(handler))
    judge = LocalJudge(_config(), stream=stream, client=FakeClient())

    with pytest.raises(JudgeUnavailableError):
        judge.complete_json("prompt", SCHEMA, _verdict)


def test_the_judge_model_is_verified_local_sized_and_expected() -> None:
    assert _judge(FakeStream(_result("{}"))).verify() == DIGEST

    with pytest.raises(JudgeModelMismatchError, match="starts deadbeef"):
        LocalJudge(
            _config(), stream=FakeStream(_result("{}")), client=FakeClient("deadbeef" + "0" * 56)
        ).verify()
    with pytest.raises(VerificationError, match="no local weights"):
        LocalJudge(_config(), stream=FakeStream(_result("{}")), client=FakeClient(size=0)).verify()
    with pytest.raises(VerificationError, match="num_ctx 8192"):
        LocalJudge(
            _config(), stream=FakeStream(_result("{}")), client=FakeClient(num_ctx=8192)
        ).verify()
    assert exit_code_for(JudgeModelMismatchError("x")) is ExitCode.VERIFICATION_FAILED


def test_the_default_config_is_the_frozen_model_with_its_window() -> None:
    settings = GenerationSettings.from_config()
    config = JudgeConfig.default(settings)

    assert (config.model, config.num_ctx, config.seed) == (settings.model, 16384, 42)
    assert config.expected_digest_prefix == "e8af2b09"
    assert JudgeConfig.default(settings, seed=7).seed == 7
    assert config.to_dict()["temperature"] == 0
    with pytest.raises(ValueError, match="deadlines"):
        _config(first_token_timeout_s=10.0, total_timeout_s=5.0)
    with pytest.raises(ValueError, match="positive"):
        _config(num_predict=0)


def test_the_call_log_counts_and_slices() -> None:
    judge = _judge(FakeStream(_result('{"verdict": 0}')))
    judge.complete_json("a", SCHEMA, _verdict)
    mark = judge.log.mark()
    judge.complete_json("bb", SCHEMA, _verdict)

    (call,) = judge.log.since(mark)
    assert (call.outcome, call.prompt_chars, call.prompt_eval_count) == (JudgeOutcome.OK, 2, 50)
    assert judge.log.counts() == {
        "ok": 2, "timeout": 0, "invalid_json": 0, "schema": 0, "cut": 0, "unavailable": 0,
    }  # fmt: skip
    assert isinstance(JudgeCallLog().counts(), dict)


def test_the_judge_logs_numbers_only_even_at_debug() -> None:
    sink = io.StringIO()
    configure_logging(logging.DEBUG, stream=sink)
    try:
        judge = _judge(FakeStream(_result(json.dumps({"verdict": SENTINEL}))))
        with pytest.raises(JudgeOutputError):
            judge.complete_json(f"{SENTINEL} prompt", SCHEMA, _verdict)
    finally:
        configure_logging()

    assert '"event": "judge.call"' in sink.getvalue()
    assert SENTINEL not in sink.getvalue()


def test_the_judge_talks_only_to_the_configured_loopback_ollama() -> None:
    from src import config

    judge = build_judge(_config())

    assert judge.config.model == "qwen2.5-coder-7b-rag"
    with pytest.raises(ConfigurationError):
        config.load_settings({"OLLAMA_BASE_URL": "http://203.0.113.9:11434"})


# --- against a fake Ollama on loopback (the real clients, no model) --------------------------


def _real_clients(base: str) -> tuple[OllamaStreamClient, OllamaHttpClient]:
    return OllamaStreamClient(base), OllamaHttpClient(base, 10.0)


def test_the_judge_end_to_end_against_a_fake_ollama() -> None:
    with FakeOllama() as fake:
        stream, client = _real_clients(fake.base_url)
        judge = LocalJudge(_config(), stream=stream, client=client)

        digest = judge.verify()
        value = judge.complete_json(f"{SENTINEL} prompt", SCHEMA, _verdict)

    assert digest.startswith("e8af2b09")
    assert value == 1
    (call,) = fake.generate_calls()
    assert call.schema_sent
    assert call.prompt_chars == len(f"{SENTINEL} prompt")


@pytest.mark.parametrize(
    ("behaviour", "kind"), [("malformed", "invalid_json"), ("schema", "schema"), ("cut", "cut")]
)
def test_unusable_fake_answers_are_typed(behaviour: str, kind: str) -> None:
    with FakeOllama(behaviour=behaviour) as fake:
        stream, client = _real_clients(fake.base_url)
        judge = LocalJudge(_config(), stream=stream, client=client)

        with pytest.raises(JudgeOutputError) as caught:
            judge.complete_json("prompt", SCHEMA, _verdict)

    assert caught.value.kind == kind


def test_a_slow_fake_hits_the_judge_deadline() -> None:
    with FakeOllama(behaviour="slow", delay_s=2.0) as fake:
        stream, client = _real_clients(fake.base_url)
        judge = LocalJudge(
            _config(first_token_timeout_s=0.3, total_timeout_s=0.6), stream=stream, client=client
        )

        with pytest.raises(JudgeTimeoutError):
            judge.complete_json("prompt", SCHEMA, _verdict)

    assert judge.log.counts()["timeout"] == 1


def test_query_embeddings_follow_the_project_recipe() -> None:
    from src.indexing.embeddings import OllamaEmbeddingAdapter, recipe_for

    with FakeOllama() as fake:
        embedder = OllamaEmbeddingAdapter(
            OllamaHttpClient(fake.base_url, 10.0), recipe_for("nomic-embed-text"), retries=0
        )
        vector = embedder.get_query_embedding("which function converts units")

    (call,) = [c for c in fake.calls if c.path == "/api/embed"]
    assert call.inputs == ("search_query: which function converts units",)
    assert call.truncate is False
    assert call.model == recipe_for("nomic-embed-text").model
    assert len(vector) == 768

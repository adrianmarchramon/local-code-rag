"""Phase 5, Step 1 (B2): the LLM, model verification, get_llm(), logs and the truncation
guard of verify-local, with fakes (no Ollama, no network)."""

from __future__ import annotations

import io
import json
import logging
import subprocess
import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from test_health_check import FakeOllamaClient

from src import config, ollama_client
from src.errors import (
    ContextBudgetError,
    GenerationTimeoutError,
    ModelNotFoundError,
    VerificationError,
)
from src.generation import llm as llm_module
from src.generation.llm import OllamaLLM, build_llm, get_llm, verify_model
from src.generation.types import AnswerMode, GenerationSettings, ModeLimits, Prompt
from src.health_check import (
    CheckContext,
    Status,
    TruncationGuardCheck,
    main,
)
from src.logging_config import configure_logging
from src.ollama_client import (
    EmbeddingResult,
    Generation,
    LocalModel,
    ModelInfo,
    StreamRequest,
    StreamResult,
)

SENTINEL = "zqsentinelllm5303"
SETTINGS = GenerationSettings(
    model="code-model",
    num_ctx=16384,
    seed=42,
    context_tokens=1600,
    chars_per_token=3.0,
    max_question_chars=2000,
    explain=ModeLimits(384, 360.0, 600.0),
    code=ModeLimits(768, 480.0, 900.0),
)


@dataclass
class ModelsClient:
    """An OllamaClient for model verification: what is listed and what show() reports."""

    models: list[LocalModel] = field(
        default_factory=lambda: [LocalModel("code-model:latest", "d" * 64, 4_683_087_243)]
    )
    num_ctx: int | None = 16384
    calls: list[str] = field(default_factory=list)

    def list_models(self) -> list[LocalModel]:
        self.calls.append("list_models")
        return list(self.models)

    def show(self, model: str) -> ModelInfo:
        self.calls.append("show")
        return ModelInfo("qwen2", 32768, 3584, self.num_ctx, None, ("completion",))

    def generate(
        self,
        model: str,
        prompt: str,
        options: Mapping[str, Any],
        keep_alive: float | str | None = None,
    ) -> Generation:
        raise AssertionError("verification never generates")

    def embed(self, model: str, inputs: Sequence[str]) -> EmbeddingResult:
        raise AssertionError("verification never embeds")


@dataclass
class FakeStream:
    """A StreamingGenerator that records requests and deadlines."""

    outcome: StreamResult | Exception | None = None
    seen: list[tuple[StreamRequest, float, float]] = field(default_factory=list)

    def generate_stream(
        self,
        request: StreamRequest,
        *,
        first_token_timeout: float,
        total_timeout: float,
        on_token: Callable[[str], None] | None = None,
    ) -> StreamResult:
        self.seen.append((request, first_token_timeout, total_timeout))
        if isinstance(self.outcome, Exception):
            raise self.outcome
        result = self.outcome or _result(f"answer {SENTINEL} [1]")
        if on_token is not None:
            on_token(result.text)
        return result


def _result(text: str, done_reason: str = "stop") -> StreamResult:
    return StreamResult(
        text, done_reason, 1200, 300, 40, 9_000_000, 1_000_000, 5_000_000, 3_000_000, 4321.0
    )


def _prompt(mode: AnswerMode = AnswerMode.EXPLAIN) -> Prompt:
    return Prompt(f"rules {SENTINEL}", f"data {SENTINEL}", mode, (), (), 0)


# --- model verification ------------------------------------------------------------------------


def test_a_local_model_with_the_configured_window_is_verified() -> None:
    assert verify_model(ModelsClient(), SETTINGS) == "d" * 64


@pytest.mark.parametrize(
    ("client", "error", "fragment"),
    [
        (ModelsClient(models=[]), ModelNotFoundError, "make models"),
        (
            ModelsClient(models=[LocalModel("code-model:latest", "d" * 64, 0)]),
            VerificationError,
            "no local weights",
        ),
        (
            ModelsClient(models=[LocalModel("code-model:cloud", "d" * 64, 9)]),
            ModelNotFoundError,
            "make models",
        ),
        (ModelsClient(num_ctx=4096), VerificationError, "num_ctx 4096"),
        (ModelsClient(num_ctx=None), VerificationError, "num_ctx None"),
    ],
)
def test_a_missing_remote_or_mis_sized_model_is_refused(
    client: ModelsClient, error: type[Exception], fragment: str
) -> None:
    with pytest.raises(error, match=fragment):
        verify_model(client, SETTINGS)


def test_a_cloud_model_with_the_configured_name_is_refused() -> None:
    client = ModelsClient(models=[LocalModel("qwen3-coder:480b-cloud", "e" * 64, 384)])
    settings = GenerationSettings(
        "qwen3-coder:480b-cloud", 16384, 42, 1600, 3.0, 2000, SETTINGS.explain, SETTINGS.code
    )

    with pytest.raises(VerificationError, match="cloud"):
        verify_model(client, settings)


# --- the LLM -------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("mode", "num_predict", "first", "total"),
    [(AnswerMode.EXPLAIN, 384, 360.0, 600.0), (AnswerMode.CODE, 768, 480.0, 900.0)],
)
def test_each_mode_sends_its_limits_and_the_prompt_parts(
    mode: AnswerMode, num_predict: int, first: float, total: float
) -> None:
    stream = FakeStream()
    llm = OllamaLLM(stream, SETTINGS, model_digest="d" * 64)
    pieces: list[str] = []

    completion = llm.complete(_prompt(mode), on_token=pieces.append)

    ((request, first_seen, total_seen),) = stream.seen
    assert (request.model, request.num_ctx, request.seed, request.num_predict) == (
        "code-model",
        16384,
        42,
        num_predict,
    )
    assert (request.system, request.prompt) == (f"rules {SENTINEL}", f"data {SENTINEL}")
    assert (first_seen, total_seen) == (first, total)
    assert str(completion) == f"answer {SENTINEL} [1]"
    assert pieces == [str(completion)]
    assert completion.model_digest == "d" * 64
    assert completion.prompt_eval_cached_count == 300


def _json_logs(run: Callable[[], object]) -> list[dict[str, Any]]:
    out = io.StringIO()
    configure_logging(logging.DEBUG, stream=out)
    try:
        run()
    except GenerationTimeoutError:
        pass
    finally:
        configure_logging(logging.INFO)
    return [json.loads(line) for line in out.getvalue().splitlines()]


def test_the_generation_log_keeps_metrics_and_never_the_content() -> None:
    llm = OllamaLLM(FakeStream(), SETTINGS, model_digest="d" * 64)

    logs = _json_logs(lambda: llm.complete(_prompt()))

    (done,) = [r for r in logs if r["event"] == "generation.done"]
    assert done["prompt_eval_count"] == 1200
    assert done["prompt_eval_cached_count"] == 300
    assert done["eval_count"] == 40
    assert done["first_token_ms"] == 4321.0
    assert done["done_reason"] == "stop"
    assert done["complete"] is True
    assert done["model_digest"] == "d" * 12
    assert SENTINEL not in json.dumps(logs)


def test_a_failed_generation_is_logged_by_type_and_re_raised() -> None:
    llm = OllamaLLM(
        FakeStream(GenerationTimeoutError(f"deadline {SENTINEL}")), SETTINGS, model_digest=None
    )

    logs = _json_logs(lambda: llm.complete(_prompt()))

    (failed,) = [r for r in logs if r["event"] == "generation.failed"]
    assert failed["error_type"] == "GenerationTimeoutError"
    assert SENTINEL not in json.dumps(failed)


def test_redacted_keys_cover_the_question_the_answer_and_the_sources() -> None:
    out = io.StringIO()
    configure_logging(logging.DEBUG, stream=out)
    try:
        logging.getLogger("t").info(
            "x",
            extra={
                "query": SENTINEL,
                "question": SENTINEL,
                "answer": SENTINEL,
                "sources": [SENTINEL],
            },
        )
    finally:
        configure_logging(logging.INFO)

    assert SENTINEL not in out.getvalue()


# --- get_llm ---------------------------------------------------------------------------------


@pytest.fixture
def patched_clients(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[str]]:
    built: list[str] = []

    def http_client(base_url: str, timeout: float) -> ModelsClient:
        built.append("http")
        return ModelsClient(
            models=[LocalModel(f"{config.CODE_MODEL}:latest", "f" * 64, 4_000_000_000)]
        )

    def stream_client(base_url: str) -> FakeStream:
        built.append("stream")
        return FakeStream()

    monkeypatch.setattr(ollama_client, "OllamaHttpClient", http_client)
    monkeypatch.setattr(ollama_client, "OllamaStreamClient", stream_client)
    llm_module.reset()
    yield built
    llm_module.reset()


def test_get_llm_builds_once_per_configuration(
    patched_clients: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    first = get_llm()
    assert get_llm() is first
    monkeypatch.setattr(config, "NUM_PREDICT_EXPLAIN", 256)
    second = get_llm()
    llm_module.reset()
    third = get_llm()

    assert second is not first
    assert third is not second
    assert patched_clients == ["http", "stream"] * 3


def test_a_failed_verification_leaves_nothing_cached(
    patched_clients: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_model(base_url: str, timeout: float) -> ModelsClient:
        return ModelsClient(models=[])

    monkeypatch.setattr(ollama_client, "OllamaHttpClient", no_model)
    with pytest.raises(ModelNotFoundError):
        get_llm()
    with pytest.raises(ModelNotFoundError):
        get_llm()  # tried again, not served from a half-built cache


def test_build_llm_verifies_before_any_generation() -> None:
    client = ModelsClient()
    stream = FakeStream()

    llm = build_llm(client, stream, SETTINGS)

    assert client.calls == ["list_models", "show"]
    assert stream.seen == []
    assert isinstance(llm, OllamaLLM)


# --- verify-local: the truncation guard ------------------------------------------------------


def _context(stream: FakeStream | None) -> CheckContext:
    return CheckContext(
        client=FakeOllamaClient(),
        base_url="http://localhost:11434",
        code_model="code-model",
        embedding_model="embed-model",
        stream_client=stream,
    )


def test_the_guard_passes_when_the_server_refuses_an_oversized_prompt() -> None:
    stream = FakeStream(ContextBudgetError("refused"))

    result = TruncationGuardCheck().run(_context(stream))

    ((request, first, total),) = stream.seen
    assert result.status is Status.PASS
    assert (request.num_ctx, request.num_predict) == (256, 1)
    assert len(request.prompt) / 3.0 > 256  # oversized even by the conservative estimate
    assert (first, total) == (120.0, 150.0)


def test_the_guard_fails_with_13_when_the_server_truncates_silently() -> None:
    with pytest.raises(VerificationError, match="truncated it silently"):
        TruncationGuardCheck().run(_context(FakeStream(_result("ok"))))


def test_the_guard_is_not_run_without_a_streaming_client() -> None:
    assert TruncationGuardCheck().run(_context(None)).status is Status.WARN


def test_main_never_builds_a_real_streaming_client_behind_an_injected_fake() -> None:
    fake = FakeOllamaClient(
        models=[
            LocalModel(config.CODE_MODEL, "a" * 64, 1),
            LocalModel(config.EMBEDDING_MODEL, "b" * 64, 1),
        ]
    )
    out = io.StringIO()

    plain = main(stdout=out, client_factory=lambda settings: fake)
    guarded_out = io.StringIO()
    guarded = main(
        stdout=guarded_out,
        client_factory=lambda settings: fake,
        stream_client_factory=lambda settings: FakeStream(ContextBudgetError("refused")),
    )

    assert plain == 0
    assert "[WARN] truncate_guard" in out.getvalue()
    assert guarded == 0
    assert "[PASS] truncate_guard" in guarded_out.getvalue()


# --- LlamaIndex globals ---------------------------------------------------------------------------


def test_the_generation_stack_sets_no_llamaindex_default_or_global_handler() -> None:
    """Fresh interpreter: the generation modules leave LlamaIndex's globals untouched (P9)."""
    code = (
        "import logging, llama_index.core as core\n"
        "from llama_index.core import Settings\n"
        "import src.generation.llm, src.generation.prompt, src.generation.verdict\n"
        "import src.generation.answer, src.generation.render, src.generation.cli\n"
        "import src.evaluation.generation_golden, src.evaluation.generation\n"
        "print(type(Settings._llm).__name__, type(Settings._embed_model).__name__,\n"
        "      core.global_handler is None, len(logging.getLogger().handlers))\n"
    )

    done = subprocess.run(  # noqa: S603 (fixed argv: this interpreter and a constant script)
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        check=True,
        cwd=Path(__file__).resolve().parents[1],
        timeout=120,
    )

    assert done.stdout.split() == ["NoneType", "NoneType", "True", "0"]

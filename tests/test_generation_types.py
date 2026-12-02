"""Phase 5, Step 1 (B1): generation settings, types, errors and the fake LLM (hermetic)."""

from __future__ import annotations

import pytest
from fake_llm import FakeLLM, FakeReply

from src.config import load_settings
from src.errors import (
    ConfigurationError,
    ContextBudgetError,
    GenerationError,
    GenerationTimeoutError,
    InvalidResponseError,
    LocalStackError,
)
from src.generation.types import (
    DONE_LENGTH,
    AnswerMode,
    Completion,
    GenerationSettings,
    LocalLLM,
    ModeLimits,
    OmittedSnippet,
    Prompt,
    SnippetRef,
)
from src.indexing.build_index import ExitCode, exit_code_for

SENTINEL = "zqsentinelgen5101"


def test_generation_defaults_are_the_owner_decisions() -> None:
    s = load_settings({})

    assert (s.generation_context_tokens, s.max_question_chars, s.generation_seed) == (
        1600,
        2000,
        42,
    )
    assert (s.num_predict_explain, s.num_predict_code) == (640, 768)  # 384 until 2026-12-03
    assert (s.first_token_timeout_explain, s.generation_timeout_explain) == (360.0, 600.0)
    assert (s.first_token_timeout_code, s.generation_timeout_code) == (480.0, 900.0)


def test_generation_settings_come_from_the_environment() -> None:
    s = load_settings(
        {
            "GENERATION_CONTEXT_TOKENS": "1200",
            "MAX_QUESTION_CHARS": "900",
            "NUM_PREDICT_CODE": "512",
            "FIRST_TOKEN_TIMEOUT_CODE": "100",
            "GENERATION_TIMEOUT_CODE": "200",
        }
    )

    assert (s.generation_context_tokens, s.max_question_chars, s.num_predict_code) == (
        1200,
        900,
        512,
    )
    assert (s.first_token_timeout_code, s.generation_timeout_code) == (100.0, 200.0)


@pytest.mark.parametrize(
    ("env", "match"),
    [
        ({"FIRST_TOKEN_TIMEOUT_EXPLAIN": "601"}, "must not exceed GENERATION_TIMEOUT_EXPLAIN"),
        ({"FIRST_TOKEN_TIMEOUT_CODE": "901"}, "must not exceed GENERATION_TIMEOUT_CODE"),
        ({"GENERATION_CONTEXT_TOKENS": "15000"}, "not less than LLM_CONTEXT_WINDOW"),
        ({"LLM_CONTEXT_WINDOW": "4096", "NUM_PREDICT_CODE": "1500"}, "LLM_CONTEXT_WINDOW"),
        ({"NUM_PREDICT_EXPLAIN": "0"}, "greater than 0"),
        ({"GENERATION_TIMEOUT_EXPLAIN": "nan"}, "finite"),
        ({"MAX_QUESTION_CHARS": "-5"}, "greater than 0"),
    ],
)
def test_invalid_generation_settings_fail_closed(env: dict[str, str], match: str) -> None:
    with pytest.raises(ConfigurationError, match=match):
        load_settings(env)


def test_mode_limits_live_in_one_place() -> None:
    settings = GenerationSettings.from_config()

    assert settings.limits(AnswerMode.EXPLAIN) == ModeLimits(640, 360.0, 600.0)
    assert settings.limits(AnswerMode.CODE) == ModeLimits(768, 480.0, 900.0)
    assert (settings.num_ctx, settings.chars_per_token) == (16384, 3.0)


def _prompt() -> Prompt:
    ref = SnippetRef(1, "node-1", f"src/{SENTINEL}.py", f"{SENTINEL}_symbol", 3, 9, None, 40)
    return Prompt(
        system=f"rules {SENTINEL}",
        user=f"data {SENTINEL}",
        mode=AnswerMode.EXPLAIN,
        snippets=(ref,),
        omitted=(OmittedSnippet(2, "node-2", 900),),
        estimated_tokens=40,
    )


def _completion(text: str, done_reason: str = "stop") -> Completion:
    return Completion(text, done_reason, "m", None, 1, 0, 1, 1, 0, 1, 1, 1.0)


def test_no_repr_leaks_content_paths_or_symbols() -> None:
    prompt = _prompt()
    completion = _completion(f"answer {SENTINEL}")

    for value in (prompt, prompt.snippets[0], completion):
        assert SENTINEL not in repr(value)
    assert "node-1" in repr(prompt.snippets[0])  # IDs and numbers stay visible


def test_a_completion_is_its_text_and_only_stop_is_complete() -> None:
    assert str(_completion("hello [1]")) == "hello [1]"
    assert _completion("x").is_complete
    assert not _completion("x", DONE_LENGTH).is_complete
    assert not _completion("x", "load").is_complete


def test_the_snippet_reference_is_path_and_lines() -> None:
    assert _prompt().snippets[0].reference == f"src/{SENTINEL}.py:3-9"


@pytest.mark.parametrize(
    ("error", "code"),
    [
        (GenerationTimeoutError("deadline"), 40),
        (ContextBudgetError("too big"), 41),
        (InvalidResponseError("blank"), 42),
    ],
)
def test_generation_errors_have_their_exit_codes(error: GenerationError, code: int) -> None:
    assert isinstance(error, LocalStackError)
    assert int(exit_code_for(error)) == code


def test_exit_codes_never_collide() -> None:
    values = [int(code) for code in ExitCode]

    assert len(values) == len(set(values))
    assert {40, 41, 42} <= set(values)


def test_the_fake_satisfies_the_protocol_streams_and_records() -> None:
    fake = FakeLLM(["first [1]", FakeReply("cut", DONE_LENGTH), GenerationTimeoutError("t")])
    llm: LocalLLM = fake
    tokens: list[str] = []

    first = llm.complete(_prompt(), on_token=tokens.append)
    cut = llm.complete(_prompt())
    with pytest.raises(GenerationTimeoutError):
        llm.complete(_prompt())

    assert "".join(tokens) == "first [1]"
    assert (str(first), first.is_complete) == ("first [1]", True)
    assert (str(cut), cut.is_complete) == ("cut", False)
    assert fake.calls == 3
    assert len(fake.prompts) == 3


def test_the_fake_refuses_a_blank_answer_like_the_client() -> None:
    with pytest.raises(InvalidResponseError):
        FakeLLM(["   "]).complete(_prompt())

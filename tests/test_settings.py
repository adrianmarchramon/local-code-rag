"""Phase 4, Step 5: ``configure_local_models()`` pins LlamaIndex's globals (owner's F4-R3).

Hermetic: no Ollama is contacted (the embedder does no I/O when built; the suite-wide guard
asserts 0 network attempts). The globals are restored after each test.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterator

import pytest
from llama_index.core import Settings
from llama_index.core.base.llms.types import ChatMessage

from src.errors import ConfigurationError
from src.indexing.embeddings import OllamaEmbeddingAdapter
from src.settings import PLACEHOLDER_MODEL, LocalLLMNotConfigured, configure_local_models


@pytest.fixture(autouse=True)
def _restore_settings(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    saved = (Settings._llm, Settings._embed_model)
    Settings._llm = None
    Settings._embed_model = None
    yield
    Settings._llm, Settings._embed_model = saved


def test_two_calls_leave_the_same_state_with_no_io(capsys: pytest.CaptureFixture[str]) -> None:
    configure_local_models()
    first = (type(Settings._llm), type(Settings._embed_model))
    configure_local_models()

    assert (type(Settings._llm), type(Settings._embed_model)) == first
    assert first == (LocalLLMNotConfigured, OllamaEmbeddingAdapter)
    assert Settings.llm.metadata.model_name == PLACEHOLDER_MODEL
    assert capsys.readouterr().out == ""  # LlamaIndex prints when it falls back to a mock


def test_the_llm_fails_closed_on_every_entry_point() -> None:
    configure_local_models()
    llm = Settings.llm

    with pytest.raises(ConfigurationError, match="Phase 5"):
        llm.complete("anything")
    with pytest.raises(ConfigurationError, match="Phase 5"):
        llm.stream_complete("anything")
    with pytest.raises(ConfigurationError, match="Phase 5"):
        llm.chat([ChatMessage(role="user", content="anything")])
    with pytest.raises(ConfigurationError, match="Phase 5"):
        asyncio.run(llm.acomplete("anything"))


def test_nothing_resolves_to_openai_or_a_mock_even_when_testing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without it, IS_TESTING silently resolves MockLLM; with it, the globals stay ours."""
    monkeypatch.setenv("IS_TESTING", "1")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-sentinel-not-a-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://203.0.113.7/v1")
    configure_local_models()

    assert type(Settings.llm) is LocalLLMNotConfigured
    assert type(Settings.embed_model) is OllamaEmbeddingAdapter


def test_the_unconfigured_default_would_have_been_a_silent_mock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The negative control: what configure_local_models() protects against."""
    monkeypatch.setenv("IS_TESTING", "1")

    assert type(Settings.llm).__name__ == "MockLLM"

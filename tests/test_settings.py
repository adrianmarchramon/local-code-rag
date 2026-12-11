"""Phase 4, Step 5: ``configure_local_models()`` pins LlamaIndex's globals (owner's F4-R3).

Hermetic: no Ollama is contacted (the embedder does no I/O when built; the suite-wide guard
asserts 0 network attempts). The globals are restored after each test.
"""

from __future__ import annotations

import asyncio
import sys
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

    with pytest.raises(ConfigurationError, match="get_llm"):
        llm.complete("anything")
    with pytest.raises(ConfigurationError, match="get_llm"):
        llm.stream_complete("anything")
    with pytest.raises(ConfigurationError, match="get_llm"):
        llm.chat([ChatMessage(role="user", content="anything")])
    with pytest.raises(ConfigurationError, match="get_llm"):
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


# --- Phase 7: LlamaIndex's optional LangChain bridge stays out of the serving path ------------

_BRIDGE_PROBE = """
import sys
sys.path.insert(0, sys.argv[1])
if sys.argv[2] == "configured":
    from src.settings import configure_local_models
    configure_local_models()
from llama_index.core import MockEmbedding
from llama_index.core.embeddings.utils import resolve_embed_model
resolve_embed_model(MockEmbedding(embed_dim=8))
family = {"langchain", "langchain_core", "langsmith", "openai"}
print(sorted({m.split(".")[0] for m in sys.modules} & family))
"""


def _loaded_after_resolving(mode: str) -> list[str]:
    import json
    import os
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": os.environ.get("HOME", "/"),
        "ORT_DISABLE_TELEMETRY": "1",
    }
    out = subprocess.run(  # noqa: S603  # this interpreter and a constant probe
        [sys.executable, "-I", "-c", _BRIDGE_PROBE, str(root), mode],
        capture_output=True, text=True, timeout=120, env=env, check=True,
    ).stdout  # fmt: skip
    return list(json.loads(out.strip().splitlines()[-1].replace("'", '"')))


def test_configured_processes_never_load_langchain_through_llama_index() -> None:
    assert _loaded_after_resolving("configured") == []


def test_without_the_block_the_bridge_would_load_langchain() -> None:
    import importlib.util

    if importlib.util.find_spec("langchain_core") is None:
        pytest.fail("the eval group must be installed (make check covers it)")
    assert "langchain_core" in _loaded_after_resolving("bare")


def test_a_bridge_loaded_earlier_is_reported_not_hidden(monkeypatch: pytest.MonkeyPatch) -> None:
    import types

    from src import settings

    monkeypatch.setitem(sys.modules, settings.LANGCHAIN_BRIDGE, types.ModuleType("bridge"))
    assert settings.block_langchain_bridge() is False
    monkeypatch.delitem(sys.modules, settings.LANGCHAIN_BRIDGE)
    assert settings.block_langchain_bridge() is True
    assert sys.modules[settings.LANGCHAIN_BRIDGE] is None

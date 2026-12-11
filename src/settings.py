"""Phase 4, Step 5: LlamaIndex's global defaults, pinned so they never resolve elsewhere.

``llama_index.core.Settings`` resolves an unset LLM or embedder to OpenAI (an import error
here, since it is not installed), to ``MockLLM`` / ``MockEmbedding`` when ``IS_TESTING`` is
set, and to the same mocks, with a ``print``, when they are set to ``None`` (read in
llama-index-core). :func:`configure_local_models` (owner's F4-R3) closes those paths:

* ``Settings.embed_model`` is the project's embedder, :func:`get_embedding_model` (no I/O
  at construction). It is a safety net: this project's code always passes the embedder
  explicitly and never reads ``Settings``.
* ``Settings.llm`` is :class:`LocalLLMNotConfigured`, which fails closed with
  :class:`~src.errors.ConfigurationError` on any use; since Phase 5 the project's LLM is
  injected explicitly with ``src.generation.llm.get_llm()`` (owner's P9).

* Phase 7 (owner's decision, 2026-12-11): LlamaIndex's optional LangChain bridge
  (``llama_index.core.bridge.langchain``) is blocked. ``resolve_embed_model`` tries to import
  it on every embedder it resolves; with the ``eval`` group installed (RAGAS depends on
  LangChain) that import succeeded and loaded LangChain, LangSmith and the OpenAI client into
  every process that serves the frozen configuration. Marked absent in ``sys.modules``, the
  import fails as it did before, the bridge's ``except ImportError`` takes over, and the
  serving path stays the one that was verified. RAGAS itself does not use the bridge. For the
  same reason ``langchain_core`` is made unimportable while the two globals are set
  (``resolve_llm`` imports it on its own), and released afterwards.

Idempotent, no I/O, no new dependency; Phases 5-7 call it at start-up.
"""

from __future__ import annotations

import logging
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, Final

from llama_index.core import Settings
from llama_index.core.base.llms.types import (
    CompletionResponse,
    CompletionResponseGen,
    LLMMetadata,
)
from llama_index.core.llms import CustomLLM

from src.errors import ConfigurationError
from src.indexing.embeddings import get_embedding_model

logger = logging.getLogger(__name__)

PLACEHOLDER_MODEL: Final = "local-llm-not-configured"
NOT_CONFIGURED: Final = (
    "LlamaIndex's Settings.llm is deliberately fail-closed: the project's local LLM is "
    "injected explicitly with src.generation.llm.get_llm(). Nothing was sent anywhere."
)


class LocalLLMNotConfigured(CustomLLM):
    """An LLM that refuses every call (chat and async variants go through ``complete``)."""

    @property
    def metadata(self) -> LLMMetadata:
        return LLMMetadata(model_name=PLACEHOLDER_MODEL)

    def complete(self, prompt: str, formatted: bool = False, **kwargs: Any) -> CompletionResponse:
        raise ConfigurationError(NOT_CONFIGURED)

    def stream_complete(
        self, prompt: str, formatted: bool = False, **kwargs: Any
    ) -> CompletionResponseGen:
        raise ConfigurationError(NOT_CONFIGURED)


LANGCHAIN_BRIDGE: Final = "llama_index.core.bridge.langchain"
OPTIONAL_LANGCHAIN: Final = ("langchain_core", "langchain")


@contextmanager
def without_optional_langchain() -> Iterator[None]:
    """While LlamaIndex resolves the pinned LLM and embedder, its optional
    ``import langchain_core`` (``resolve_llm``) fails as it did before the ``eval`` group was
    installed; afterwards the names are released (RAGAS imports ``langchain_core`` itself)."""
    blocked = [name for name in OPTIONAL_LANGCHAIN if name not in sys.modules]
    for name in blocked:
        sys.modules[name] = None  # type: ignore[assignment]  # import now fails
    try:
        yield
    finally:
        for name in blocked:
            if sys.modules.get(name) is None:
                sys.modules.pop(name, None)


def block_langchain_bridge() -> bool:
    """Make LlamaIndex's optional LangChain bridge unimportable; False if it was already loaded."""
    if sys.modules.get(LANGCHAIN_BRIDGE) is not None:
        return False
    sys.modules[LANGCHAIN_BRIDGE] = None  # type: ignore[assignment]  # import now fails
    return True


def configure_local_models() -> None:
    """Point LlamaIndex's globals at the local embedder and a fail-closed LLM (see above)."""
    if not block_langchain_bridge():
        logger.warning(
            "settings.langchain_bridge_loaded",
            extra={"component": "settings", "bridge": LANGCHAIN_BRIDGE},
        )
    with without_optional_langchain():
        Settings.embed_model = get_embedding_model()
        Settings.llm = LocalLLMNotConfigured()
    logger.info(
        "settings.configured",
        extra={"component": "settings", "llm": PLACEHOLDER_MODEL, "embedder": "local"},
    )

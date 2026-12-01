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

Idempotent, no I/O, no new dependency; Phases 5-7 call it at start-up.
"""

from __future__ import annotations

import logging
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


def configure_local_models() -> None:
    """Point LlamaIndex's globals at the local embedder and a fail-closed LLM (see above)."""
    Settings.embed_model = get_embedding_model()
    Settings.llm = LocalLLMNotConfigured()
    logger.info(
        "settings.configured",
        extra={"component": "settings", "llm": PLACEHOLDER_MODEL, "embedder": "local"},
    )

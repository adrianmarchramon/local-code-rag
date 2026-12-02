"""Phase 5, Step 1: the local LLM client (owner's P2, P3, G8, D2-D5).

* :class:`OllamaLLM` implements :class:`~src.generation.types.LocalLLM` on the streaming
  client of :mod:`src.ollama_client`: one request per prompt, with the mode's ``num_predict``
  and deadlines, ``num_ctx`` from the configuration, temperature 0, a fixed seed and
  ``truncate``/``shift`` off. ``str(completion)`` is the model's text as is; warnings are
  added by the Step 6 orchestration.
* :func:`verify_model` checks the configured code model before the first generation: in
  the local store, with local weights, not a cloud model, and ``show`` reporting the
  configured window (G8). Its digest is logged with every generation, not pinned.
* :func:`get_llm` builds and verifies one instance per process and configuration on the
  first call (lock; :func:`reset` drops it); tests use :func:`build_llm` with fakes.
  Nothing happens at import time, and ``Settings.llm`` stays fail-closed (P9).

Logs are metadata only (``generation.done`` / ``generation.failed``): counts, durations,
the mode, the model and its digest, never the question, the prompt or the answer.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Final

from src.errors import GenerationError, ModelNotFoundError, VerificationError
from src.generation.types import Completion, GenerationSettings, LocalLLM, Prompt, TokenCallback
from src.model_names import is_cloud_model, normalize_model_name
from src.ollama_client import OllamaClient, StreamingGenerator, StreamRequest

logger = logging.getLogger(__name__)
_COMPONENT: Final = "generation"
FIX_COMMAND: Final = "make models"


def verify_model(client: OllamaClient, settings: GenerationSettings) -> str:
    """Return the code model's digest after checking it is local and sized as configured."""
    wanted = normalize_model_name(settings.model)
    found = next((m for m in client.list_models() if normalize_model_name(m.name) == wanted), None)
    if found is None:
        raise ModelNotFoundError(settings.model, FIX_COMMAND)
    if found.size_bytes <= 0 or is_cloud_model(found.name):
        raise VerificationError(
            f"{settings.model!r} has no local weights (size {found.size_bytes} B): it is a "
            "remote/cloud model and would send prompts to external servers."
        )
    num_ctx = client.show(settings.model).num_ctx
    if num_ctx != settings.num_ctx:
        raise VerificationError(
            f"{settings.model!r} reports num_ctx {num_ctx}, not the configured "
            f"LLM_CONTEXT_WINDOW {settings.num_ctx}. Rebuild it with `{FIX_COMMAND}`."
        )
    return found.digest


def _ms(nanoseconds: int | None) -> float | None:
    return None if nanoseconds is None else round(nanoseconds / 1e6, 1)


class OllamaLLM:
    """The project's local LLM (see the module docstring)."""

    def __init__(
        self, stream: StreamingGenerator, settings: GenerationSettings, *, model_digest: str | None
    ) -> None:
        self._stream = stream
        self._settings = settings
        self._digest = model_digest

    @property
    def settings(self) -> GenerationSettings:
        return self._settings

    @property
    def model_digest(self) -> str | None:
        """The digest verified at start (logged and fingerprinted, not pinned: G8)."""
        return self._digest

    def complete(self, prompt: Prompt, *, on_token: TokenCallback | None = None) -> Completion:
        limits = self._settings.limits(prompt.mode)
        request = StreamRequest(
            model=self._settings.model,
            system=prompt.system,
            prompt=prompt.user,
            num_ctx=self._settings.num_ctx,
            seed=self._settings.seed,
            num_predict=limits.num_predict,
        )
        started = time.perf_counter()
        base = {
            "component": _COMPONENT,
            "mode": prompt.mode.value,
            "snippets": len(prompt.snippets),
            "omitted": len(prompt.omitted),
            "estimated_snippet_tokens": prompt.estimated_tokens,
            "neutralized_tokens": prompt.neutralized,
            "model": self._settings.model,
            "model_digest": None if self._digest is None else self._digest[:12],
        }
        try:
            result = self._stream.generate_stream(
                request,
                first_token_timeout=limits.first_token_timeout_s,
                total_timeout=limits.total_timeout_s,
                on_token=on_token,
            )
        except GenerationError as error:
            logger.warning(
                "generation.failed",
                extra={
                    **base,
                    "error_type": type(error).__name__,
                    "duration_ms": round((time.perf_counter() - started) * 1000, 1),
                },
            )
            raise
        completion = Completion(
            text=result.text,
            done_reason=result.done_reason,
            model=self._settings.model,
            model_digest=self._digest,
            prompt_eval_count=result.prompt_eval_count,
            prompt_eval_cached_count=result.prompt_eval_cached_count,
            eval_count=result.eval_count,
            total_duration_ns=result.total_duration_ns,
            load_duration_ns=result.load_duration_ns,
            prompt_eval_duration_ns=result.prompt_eval_duration_ns,
            eval_duration_ns=result.eval_duration_ns,
            first_token_ms=result.first_token_ms,
        )
        logger.info(
            "generation.done",
            extra={
                **base,
                "done_reason": completion.done_reason,
                "complete": completion.is_complete,
                "prompt_eval_count": completion.prompt_eval_count,
                "prompt_eval_cached_count": completion.prompt_eval_cached_count,
                "eval_count": completion.eval_count,
                "first_token_ms": completion.first_token_ms,
                "load_ms": _ms(completion.load_duration_ns),
                "prompt_eval_ms": _ms(completion.prompt_eval_duration_ns),
                "eval_ms": _ms(completion.eval_duration_ns),
                "duration_ms": round((time.perf_counter() - started) * 1000, 1),
            },
        )
        return completion


def build_llm(
    client: OllamaClient, stream: StreamingGenerator, settings: GenerationSettings
) -> OllamaLLM:
    """Verify the model with ``client`` and build the LLM on ``stream`` (injectable)."""
    digest = verify_model(client, settings)
    logger.info(
        "generation.model_verified",
        extra={"component": _COMPONENT, "model": settings.model, "model_digest": digest[:12]},
    )
    return OllamaLLM(stream, settings, model_digest=digest)


_LOCK: Final = threading.Lock()
_CACHE: dict[str, tuple[GenerationSettings, str, OllamaLLM]] = {}


def get_llm() -> LocalLLM:
    """The process's verified local LLM for the current configuration (Phases 5-7)."""
    from src import config
    from src.ollama_client import OllamaHttpClient, OllamaStreamClient

    settings = GenerationSettings.from_config()
    base_url = config.OLLAMA_BASE_URL
    with _LOCK:
        cached = _CACHE.get("llm")
        if cached is not None and cached[0] == settings and cached[1] == base_url:
            return cached[2]
        _CACHE.pop("llm", None)  # a failed build leaves nothing behind
        llm = build_llm(
            OllamaHttpClient(base_url, config.REQUEST_TIMEOUT),
            OllamaStreamClient(base_url),
            settings,
        )
        _CACHE["llm"] = (settings, base_url, llm)
        return llm


def reset() -> None:
    """Drop the cached LLM (tests; a configuration change)."""
    with _LOCK:
        _CACHE.clear()

"""Ollama access behind a small Protocol, plus the adapter over the ``ollama`` package.

Checks and tests depend on :class:`OllamaClient` and the plain dataclasses below, never on
``ollama`` types, so they can run against in-memory fakes.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Final, Protocol

import httpx

from src.errors import (
    ContextBudgetError,
    EmbeddingInputTooLongError,
    GenerationTimeoutError,
    InvalidResponseError,
    ModelNotFoundError,
    OllamaUnavailableError,
    VerificationError,
)

# Phase 8 (H27): importing ``ollama`` builds the package's default client (``_client =
# Client()`` in its ``__init__``), which reads the environment: the proxy variables, then
# ``SSL_CERT_FILE``/``SSL_CERT_DIR`` (httpx's ``trust_env``) and ``OLLAMA_HOST``. A SOCKS or
# malformed proxy, a missing CA file or a malformed ``OLLAMA_HOST`` made the import itself
# fail, so ``make api``, ``make index`` and the other CLIs died before reading their settings.
# This project never uses that client (:class:`OllamaHttpClient` builds its own, with an
# explicit host and ``trust_env=False``), so the import runs with those variables hidden and
# they are put back, unchanged, as soon as it returns. It happens once, at start-up.
_READ_BY_THE_DEFAULT_CLIENT: Final = frozenset({"OLLAMA_HOST", "SSL_CERT_FILE", "SSL_CERT_DIR"})


def _read_by_the_default_client(name: str) -> bool:
    """Whether the default client reads ``name`` (proxies by urllib's rule: any ``*_proxy``)."""
    return name.lower().endswith("_proxy") or name in _READ_BY_THE_DEFAULT_CLIENT


@contextmanager
def _hidden_from_the_default_client() -> Iterator[None]:
    hidden = {name: os.environ[name] for name in os.environ if _read_by_the_default_client(name)}
    for name in hidden:
        del os.environ[name]
    try:
        yield
    finally:
        os.environ.update(hidden)


with _hidden_from_the_default_client():
    import ollama

_MAX_SERVER_MESSAGE_CHARS: Final = 300
# Ollama 0.34.0's answer to /api/embed with truncate=false and an input over the model's
# context (HTTP 400), measured on 2026-11-27; pinned by tests/test_ollama_client.py.
INPUT_TOO_LONG_MESSAGE: Final = "the input length exceeds the context length"


@dataclass(frozen=True, slots=True)
class LocalModel:
    """One entry of the local model store (``ollama list``)."""

    name: str
    digest: str
    size_bytes: int


@dataclass(frozen=True, slots=True)
class ModelInfo:
    """What ``ollama show`` reports about a model (unreported fields are None)."""

    architecture: str | None
    context_length: int | None
    embedding_length: int | None
    num_ctx: int | None
    parent_model: str | None
    capabilities: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Generation:
    """A non-streamed completion with Ollama's own counters (durations in ns)."""

    text: str
    total_duration_ns: int | None
    load_duration_ns: int | None
    prompt_eval_count: int | None
    eval_count: int | None
    eval_duration_ns: int | None


@dataclass(frozen=True, slots=True)
class EmbeddingResult:
    """Vectors for a batch of inputs (durations in ns)."""

    vectors: list[list[float]]
    total_duration_ns: int | None
    load_duration_ns: int | None
    prompt_eval_count: int | None = None  # Phase 3: tokens of the whole batch, as reported


@dataclass(frozen=True, slots=True)
class RunningModel:
    """A model currently loaded by the server (``ollama ps``)."""

    name: str
    context_length: int | None
    size_bytes: int


class OllamaClient(Protocol):
    """The subset of the Ollama API this project relies on."""

    def list_models(self) -> list[LocalModel]: ...

    def show(self, model: str) -> ModelInfo: ...

    def generate(
        self,
        model: str,
        prompt: str,
        options: Mapping[str, Any],
        keep_alive: float | str | None = None,
    ) -> Generation: ...

    def embed(self, model: str, inputs: Sequence[str]) -> EmbeddingResult: ...


def _as_int(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _num_ctx_from_parameters(parameters: str | None) -> int | None:
    for line in (parameters or "").splitlines():
        key, _, value = line.strip().partition(" ")
        if key == "num_ctx":
            try:
                return int(value.strip())
            except ValueError:
                return None
    return None


class OllamaHttpClient:
    """:class:`OllamaClient` over ``ollama.Client``, configured for local-only use.

    * explicit host from configuration (``OLLAMA_HOST`` is never consulted);
    * finite timeout (the package default is none);
    * redirects not followed, so a local server cannot bounce a request elsewhere;
    * ``trust_env=False``, so proxy variables can never route local traffic via a proxy.

    ``transport`` exists for tests (``httpx.MockTransport``); production leaves it None.
    """

    def __init__(
        self, base_url: str, timeout: float, *, transport: httpx.BaseTransport | None = None
    ) -> None:
        options: dict[str, Any] = {
            "timeout": timeout,
            "follow_redirects": False,
            "trust_env": False,
        }
        if transport is not None:
            options["transport"] = transport
        self._client = ollama.Client(host=base_url, **options)
        self._base_url = base_url
        self._timeout = timeout
        self._transport = transport

    def list_models(self) -> list[LocalModel]:
        with self._translate_errors():
            response = self._client.list()
        return [
            LocalModel(name=m.model or "", digest=m.digest or "", size_bytes=int(m.size or 0))
            for m in response.models
        ]

    def show(self, model: str) -> ModelInfo:
        with self._translate_errors(model):
            response = self._client.show(model)
        info: Mapping[str, Any] = response.modelinfo or {}
        architecture = info.get("general.architecture")
        prefix = architecture if isinstance(architecture, str) else ""
        parent = response.details.parent_model if response.details else None
        return ModelInfo(
            architecture=prefix or None,
            context_length=_as_int(info.get(f"{prefix}.context_length")),
            embedding_length=_as_int(info.get(f"{prefix}.embedding_length")),
            num_ctx=_num_ctx_from_parameters(response.parameters),
            parent_model=parent or None,
            capabilities=tuple(response.capabilities or ()),
        )

    def generate(
        self,
        model: str,
        prompt: str,
        options: Mapping[str, Any],
        keep_alive: float | str | None = None,
    ) -> Generation:
        with self._translate_errors(model):
            response = self._client.generate(
                model=model,
                prompt=prompt,
                options=dict(options),
                keep_alive=keep_alive,
                stream=False,
            )
        return Generation(
            text=response.response or "",
            total_duration_ns=response.total_duration,
            load_duration_ns=response.load_duration,
            prompt_eval_count=response.prompt_eval_count,
            eval_count=response.eval_count,
            eval_duration_ns=response.eval_duration,
        )

    def embed(
        self, model: str, inputs: Sequence[str], *, truncate: bool | None = None
    ) -> EmbeddingResult:
        """Embed ``inputs``; ``truncate`` (Phase 3) is sent only when it is not None.

        With ``truncate=False`` an input over the model's context raises
        :class:`EmbeddingInputTooLongError` instead of being cut silently.
        """
        with self._translate_errors(model):
            response = self._client.embed(model=model, input=list(inputs), truncate=truncate)
        return EmbeddingResult(
            vectors=[[float(x) for x in vector] for vector in response.embeddings],
            total_duration_ns=response.total_duration,
            load_duration_ns=response.load_duration,
            prompt_eval_count=response.prompt_eval_count,
        )

    def version(self) -> str:
        """The server's version (``GET /api/version``), with the same hardened settings.

        The ``ollama`` package does not expose this endpoint, so a short-lived ``httpx``
        client is built with the same host, timeout, redirect and proxy policy.
        """
        options: dict[str, Any] = {
            "base_url": self._base_url,
            "timeout": self._timeout,
            "follow_redirects": False,
            "trust_env": False,
        }
        if self._transport is not None:
            options["transport"] = self._transport
        with self._translate_errors(), httpx.Client(**options) as client:
            response = client.get("/api/version")
            if response.status_code != httpx.codes.OK:
                raise VerificationError(
                    f"Ollama at {self._base_url} returned HTTP {response.status_code} for "
                    "/api/version."
                )
            try:
                payload: object = response.json()
            except ValueError as exc:  # json.JSONDecodeError
                raise VerificationError(
                    f"Ollama at {self._base_url} returned a non-JSON /api/version answer."
                ) from exc
        version = payload.get("version") if isinstance(payload, dict) else None
        if not isinstance(version, str) or not version:
            raise VerificationError(f"Ollama at {self._base_url} returned no version string.")
        return version

    def running_models(self) -> list[RunningModel]:
        """Models loaded right now, with the context length the server allocated."""
        with self._translate_errors():
            response = self._client.ps()
        return [
            RunningModel(
                name=m.name or m.model or "",
                context_length=m.context_length,
                size_bytes=int(m.size or 0),
            )
            for m in response.models
        ]

    @contextmanager
    def _translate_errors(self, model: str | None = None) -> Iterator[None]:
        """Map ``ollama``/``httpx`` failures to this project's typed errors."""
        try:
            yield
        except ollama.ResponseError as exc:
            if exc.status_code == 404 and model is not None:
                raise ModelNotFoundError(model) from exc
            if exc.status_code == httpx.codes.BAD_REQUEST and exc.error == INPUT_TOO_LONG_MESSAGE:
                raise EmbeddingInputTooLongError(
                    f"An input to {model!r} exceeds its context length (truncate is off)."
                ) from exc
            message = str(exc.error)[:_MAX_SERVER_MESSAGE_CHARS]
            raise VerificationError(
                f"Ollama at {self._base_url} returned HTTP {exc.status_code}: {message}"
            ) from exc
        except httpx.TimeoutException as exc:
            raise OllamaUnavailableError(
                f"Ollama at {self._base_url} did not answer within {self._timeout:g} s. A cold "
                "model load on CPU can be slow: retry, or raise REQUEST_TIMEOUT."
            ) from exc
        except ConnectionError as exc:  # what ollama raises for httpx.ConnectError
            raise OllamaUnavailableError(
                f"Cannot connect to Ollama at {self._base_url}. Start it (`sudo systemctl "
                "start ollama` or `ollama serve`) and check OLLAMA_BASE_URL."
            ) from exc
        except httpx.TransportError as exc:
            raise OllamaUnavailableError(
                f"Connection to Ollama at {self._base_url} failed ({type(exc).__name__})."
            ) from exc


# --- Phase 5, Step 1: streaming generation -------------------------------------------------
#
# Separate from the OllamaClient protocol and its non-streaming generate() (owner's D1): the
# answer is streamed (P3) as newline-delimited JSON from POST /api/generate with the exact
# payload of StreamRequest.payload(). truncate:false and shift:false are not documented by
# Ollama nor exposed by ollama-python 0.6.3, but server 0.34.0 honours them (measured on
# 2026-12-01): an oversized prompt is refused with HTTP 400 exceed_context_size_error
# instead of being cut silently, and the context never shifts during generation.
#
# Deadlines (owner's G1, P1, G7): a watchdog timer per deadline closes the connection from
# outside when it fires, so they hold even if the server goes silent (checking the clock
# between fragments would not be enough). As a backstop, httpx's per-read timeout is the
# total deadline plus a few seconds. An expired deadline is GenerationTimeoutError (exit
# 40), never OllamaUnavailableError. One generation runs at a time per process (D4); the
# deadlines start once it is this request's turn. Messages carry states and numbers only.

GENERATE_PATH: Final = "/api/generate"
DONE_REASONS: Final = frozenset({"stop", "length"})
EXCEED_CONTEXT_ERROR: Final = "exceed_context_size_error"
_SAFE_LABEL: Final = re.compile(r"[a-z_]{1,64}")
_MAX_ERROR_BODY: Final = 64 * 1024
_GENERATION_LOCK: Final = threading.Lock()


@dataclass(frozen=True, slots=True)
class StreamRequest:
    """What one generation sends; :meth:`payload` is the exact JSON body, nothing more."""

    model: str
    system: str = field(repr=False)
    prompt: str = field(repr=False)
    num_ctx: int
    seed: int
    num_predict: int
    # Phase 7 (additive): a JSON schema for Ollama's structured output (the RAGAS judge). None
    # (every generation) leaves the payload exactly as it was: the key is not sent at all.
    format: Mapping[str, Any] | None = field(default=None, repr=False)

    def payload(self) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.model,
            "system": self.system,
            "prompt": self.prompt,
            "stream": True,
            "options": {
                "num_ctx": self.num_ctx,
                "temperature": 0,
                "seed": self.seed,
                "num_predict": self.num_predict,
            },
            "truncate": False,
            "shift": False,
        }
        if self.format is not None:
            body["format"] = dict(self.format)
        return body


@dataclass(frozen=True, slots=True)
class StreamResult:
    """The streamed text and the final object's counters (durations in ns)."""

    text: str = field(repr=False)
    done_reason: str
    prompt_eval_count: int | None
    prompt_eval_cached_count: int | None
    eval_count: int | None
    total_duration_ns: int | None
    load_duration_ns: int | None
    prompt_eval_duration_ns: int | None
    eval_duration_ns: int | None
    first_token_ms: float | None


class Timer(Protocol):
    """The part of ``threading.Timer`` the watchdog uses (injectable in tests)."""

    def start(self) -> None: ...

    def cancel(self) -> None: ...


TimerFactory = Callable[[float, Callable[[], None]], Timer]


def _thread_timer(seconds: float, action: Callable[[], None]) -> Timer:
    timer = threading.Timer(seconds, action)
    timer.daemon = True
    return timer


class StreamingGenerator(Protocol):
    """Streams one generation within its deadlines."""

    def generate_stream(
        self,
        request: StreamRequest,
        *,
        first_token_timeout: float,
        total_timeout: float,
        on_token: Callable[[str], None] | None = None,
    ) -> StreamResult: ...


class _Watch:
    """Records which deadline fired first and closes whatever is attached when it does."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.expired: str | None = None
        self._closers: list[Callable[[], None]] = []

    def attach(self, closer: Callable[[], None]) -> None:
        with self._lock:
            self._closers.append(closer)
            fired = self.expired is not None
        if fired:
            closer()

    def fire(self, which: str) -> None:
        with self._lock:
            if self.expired is not None:
                return
            self.expired = which
            closers = list(self._closers)
        for closer in reversed(closers):  # the response first, then the client
            try:
                closer()
            except (httpx.HTTPError, OSError, RuntimeError):  # closing a dying connection
                continue


def _int(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _label(value: object) -> str:
    """A server-provided label, kept only if it is a plain identifier (never free text)."""
    return value if isinstance(value, str) and _SAFE_LABEL.fullmatch(value) else "unrecognized"


def _parse_error(raw: object) -> tuple[str, int | None, int | None]:
    """(type, n_prompt_tokens, n_ctx) from Ollama's error field; free text is discarded."""
    inner: object = raw
    if isinstance(raw, str):
        try:
            inner = json.loads(raw)
        except ValueError:
            return "unrecognized", None, None
    if isinstance(inner, dict) and isinstance(inner.get("error"), dict):
        inner = inner["error"]
    if not isinstance(inner, dict):
        return "unrecognized", None, None
    return _label(inner.get("type")), _int(inner.get("n_prompt_tokens")), _int(inner.get("n_ctx"))


def _error_for(raw: object, where: str) -> ContextBudgetError | InvalidResponseError:
    kind, prompt_tokens, n_ctx = _parse_error(raw)
    if kind == EXCEED_CONTEXT_ERROR:
        return ContextBudgetError(
            f"The server refused the prompt ({where}): {prompt_tokens} tokens for a context of "
            f"{n_ctx} (truncation is off). Shorten the question or GENERATION_CONTEXT_TOKENS."
        )
    return InvalidResponseError(f"Ollama reported an error ({where}, type {kind}).")


class OllamaStreamClient:
    """:class:`StreamingGenerator` over a hardened httpx client (see the section comment)."""

    def __init__(
        self,
        base_url: str,
        *,
        connect_timeout: float = 10.0,
        backstop_s: float = 5.0,
        transport: httpx.BaseTransport | None = None,
        clock: Callable[[], float] = time.monotonic,
        timer_factory: TimerFactory = _thread_timer,
    ) -> None:
        self._base_url = base_url
        self._connect_timeout = connect_timeout
        self._backstop_s = backstop_s
        self._transport = transport
        self._clock = clock
        self._timer_factory = timer_factory

    def generate_stream(
        self,
        request: StreamRequest,
        *,
        first_token_timeout: float,
        total_timeout: float,
        on_token: Callable[[str], None] | None = None,
    ) -> StreamResult:
        if not request.system.strip():
            raise ValueError("the system prompt must not be empty (the model's default applies)")
        if not 0 < first_token_timeout <= total_timeout:
            raise ValueError("deadlines must satisfy 0 < first_token_timeout <= total_timeout")
        with _GENERATION_LOCK:
            return self._run(request, first_token_timeout, total_timeout, on_token)

    def _client(self, total_timeout: float) -> httpx.Client:
        options: dict[str, Any] = {
            "base_url": self._base_url,
            "timeout": httpx.Timeout(
                total_timeout + self._backstop_s, connect=self._connect_timeout
            ),
            "follow_redirects": False,
            "trust_env": False,
        }
        if self._transport is not None:
            options["transport"] = self._transport
        return httpx.Client(**options)

    def _run(
        self,
        request: StreamRequest,
        first_token_timeout: float,
        total_timeout: float,
        on_token: Callable[[str], None] | None,
    ) -> StreamResult:
        started = self._clock()
        watch = _Watch()
        first_timer = self._timer_factory(first_token_timeout, lambda: watch.fire("first token"))
        total_timer = self._timer_factory(total_timeout, lambda: watch.fire("total"))
        deadlines = {"first token": first_token_timeout, "total": total_timeout}
        client = self._client(total_timeout)
        watch.attach(client.close)
        first_timer.start()
        total_timer.start()
        try:
            with client.stream("POST", GENERATE_PATH, json=request.payload()) as response:
                watch.attach(response.close)
                if response.status_code != httpx.codes.OK:
                    raise self._status_error(response, request.model)
                return self._consume(response, watch, first_timer, started, on_token, deadlines)
        except (httpx.TransportError, httpx.StreamError) as error:
            if watch.expired is not None:
                raise self._timeout(watch.expired, deadlines) from None
            if isinstance(error, httpx.TimeoutException):
                raise GenerationTimeoutError(
                    f"Ollama sent nothing for {total_timeout + self._backstop_s:g} s."
                ) from None
            raise OllamaUnavailableError(
                f"The connection to Ollama at {self._base_url} failed or was lost during "
                f"generation ({type(error).__name__})."
            ) from None
        finally:
            first_timer.cancel()
            total_timer.cancel()
            client.close()

    def _consume(
        self,
        response: httpx.Response,
        watch: _Watch,
        first_timer: Timer,
        started: float,
        on_token: Callable[[str], None] | None,
        deadlines: Mapping[str, float],
    ) -> StreamResult:
        pieces: list[str] = []
        first_token_ms: float | None = None
        final: dict[str, Any] | None = None
        for line in response.iter_lines():
            if watch.expired is not None:
                break
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except ValueError:
                raise InvalidResponseError("Ollama sent a malformed line in the stream.") from None
            if not isinstance(item, dict):
                raise InvalidResponseError("Ollama sent a line that is not a JSON object.")
            if "error" in item:
                raise _error_for(item["error"], "in the stream")
            piece = item.get("response")
            if isinstance(piece, str) and piece:
                if first_token_ms is None:
                    first_token_ms = round((self._clock() - started) * 1000, 1)
                    first_timer.cancel()
                pieces.append(piece)
                if on_token is not None:
                    on_token(piece)
            if item.get("done") is True:
                final = item
                break
        if watch.expired is not None:
            raise self._timeout(watch.expired, deadlines)
        if final is None:
            raise InvalidResponseError("The stream ended without its final object.")
        reason = final.get("done_reason")
        if reason not in DONE_REASONS:
            raise InvalidResponseError(f"Ollama ended with done_reason {_label(reason)}.")
        text = "".join(pieces)
        if not text.strip():
            raise InvalidResponseError("The model returned a blank answer.")
        return StreamResult(
            text=text,
            done_reason=str(reason),
            prompt_eval_count=_int(final.get("prompt_eval_count")),
            prompt_eval_cached_count=_int(final.get("prompt_eval_cached_count")),
            eval_count=_int(final.get("eval_count")),
            total_duration_ns=_int(final.get("total_duration")),
            load_duration_ns=_int(final.get("load_duration")),
            prompt_eval_duration_ns=_int(final.get("prompt_eval_duration")),
            eval_duration_ns=_int(final.get("eval_duration")),
            first_token_ms=first_token_ms,
        )

    @staticmethod
    def _timeout(which: str, deadlines: Mapping[str, float]) -> GenerationTimeoutError:
        return GenerationTimeoutError(
            f"The {which} deadline of {deadlines[which]:g} s expired; the partial answer, if any, "
            "is incomplete and was not returned."
        )

    @staticmethod
    def _status_error(
        response: httpx.Response, model: str
    ) -> ModelNotFoundError | ContextBudgetError | InvalidResponseError:
        if response.status_code == httpx.codes.NOT_FOUND:
            return ModelNotFoundError(model, "make models")
        body = b""
        for chunk in response.iter_bytes():
            body += chunk
            if len(body) > _MAX_ERROR_BODY:
                break
        try:
            parsed = json.loads(body[:_MAX_ERROR_BODY])
        except ValueError:
            parsed = None
        raw = parsed.get("error") if isinstance(parsed, dict) else None
        error = _error_for(raw, f"HTTP {response.status_code}")
        if isinstance(error, ContextBudgetError):
            return error
        return InvalidResponseError(
            f"Ollama returned HTTP {response.status_code} ({_parse_error(raw)[0]})."
        )

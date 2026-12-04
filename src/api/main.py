"""Phase 6, Steps 2 and 4: the FastAPI service (``create_app``) and its routes.

Importing this module loads nothing and opens nothing: :func:`create_app` builds the app, and
its ``lifespan`` loads the resources once, in the CLI's order: ``configure_local_models()`` ->
the network guard (entered and left in the event-loop thread, for the whole service) -> nodes
-> verified index -> retrieval pipeline -> verified LLM (:func:`src.api.service.
load_serving_resources`, run in the heavy-operation thread). A failed start-up records its
``ExitCode`` in ``app.state.startup_failure`` and re-raises; the launcher reports it.

Routes:

* ``GET /health`` (async, no thread): ``ok`` | ``indexing`` | ``degraded`` and whether the
  loaded index is still current.
* ``GET /info`` (async): metadata the UI needs (question limit, modes, languages, deadlines,
  model and embedder digests, retrieval mode, index generation); no parameter can be set.
* ``POST /ask``: checks the question (400/422), the degraded flag (503), the index (503 if
  stale) and admission (429 queue full, 503 while indexing) **before** the first byte, then
  streams NDJSON (:mod:`src.api.streaming`).
* ``POST /index``: off unless ``API_ENABLE_INDEX=1``; only the configured repository; an
  optional local token (``X-Index-Token``, compared in constant time); never waits (409);
  builds and loads first, swaps the resources at the end, then closes the old generation.

FastAPI's own ``/docs`` and ``/redoc`` are off (their CDN would make the browser call a third
party): ``/docs`` is this project's self-hosted Swagger UI (:mod:`src.api.docs_ui`), verified at
every start-up, 404 when its files are missing; ReDoc stays off; ``/openapi.json`` stays.
Errors are fixed JSON bodies (:mod:`src.api.errors`); the middleware is
:mod:`src.api.middleware`.
"""

from __future__ import annotations

import asyncio
import hmac
import logging
import os
import time
from collections.abc import AsyncIterator, Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Final, Literal

from fastapi import FastAPI, Header, Request
from fastapi.exceptions import RequestValidationError
from fastapi.telemetry import TelemetryConfig
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.responses import JSONResponse

from src.api.docs_ui import (
    DEFAULT_ASSETS_ROOT,
    DEFAULT_LOCK,
    install_docs,
    load_configured_assets,
)
from src.api.errors import ApiError, ErrorInfo, error_for, error_for_exit
from src.api.gate import HeavyGate
from src.api.middleware import AccessLog, BodyLimit, HostCheck, OriginCheck, error_response
from src.api.schemas import (
    AskRequest,
    Deadlines,
    HealthResponse,
    IndexInfo,
    IndexRequest,
    IndexResponse,
    InfoResponse,
)
from src.api.service import BuildFn, LoadFn, build_configured_index, rebuild
from src.api.settings import ApiSettings, load_api_settings, read_index_token
from src.api.state import AppState
from src.api.streaming import MEDIA_TYPE, AskRun, NdjsonStream
from src.errors import IndexLockedError, LocalStackError, StaleIndexError
from src.generation.prompt import check_question
from src.generation.types import AnswerMode, GenerationSettings
from src.indexing.build_index import ExitCode, exit_code_for
from src.network_guard import NetworkGuard

logger = logging.getLogger(__name__)
_COMPONENT: Final = "api"
TITLE: Final = "local-code-rag API (local only)"
INDEXED: Final = "The configured repository was indexed."
# FastAPI 0.165 ships native OpenTelemetry: inert while no provider is configured (measured),
# but FASTAPI_OTEL_AUTO_CONFIGURE=true plus an OTLP endpoint in the environment would add
# exporters (with exception messages). Off, whatever the environment says (criterion 5g).
NO_TELEMETRY: Final[TelemetryConfig] = {
    "tracing": False,
    "metrics": False,
    "logs": False,
    "operation_spans": False,
    "auto_configure": False,
}


@dataclass(frozen=True, slots=True)
class Deps:
    """What the service depends on; real by default, replaced by fakes in tests."""

    load: LoadFn | None = None  # default: load_serving_resources(repo, rules)
    build: BuildFn = build_configured_index
    guard: Callable[[], NetworkGuard] | None = None  # default: LOCAL_ALLOWED_HOSTS
    configure: Callable[[], None] | None = None  # default: configure_local_models
    repo: Path | None = None  # default: REPO_PATH
    rules: Path | None = None  # default: INGEST_IGNORE_FILE
    docs_lock: Path = DEFAULT_LOCK  # the pinned Swagger UI files (config/docs_ui.json)
    docs_root: Path = DEFAULT_ASSETS_ROOT  # where make provision-docs-ui put them


@dataclass(frozen=True, slots=True)
class _Resolved:
    load: LoadFn
    build: BuildFn
    guard: Callable[[], NetworkGuard]
    configure: Callable[[], None]
    repo: Path
    rules: Path
    docs_lock: Path
    docs_root: Path


def _resolve(deps: Deps) -> _Resolved:
    from src import config
    from src.api.service import load_serving_resources
    from src.settings import configure_local_models

    repo = deps.repo if deps.repo is not None else config.REPO_PATH
    rules = deps.rules if deps.rules is not None else config.INGEST_IGNORE_FILE
    allowed = config.LOCAL_ALLOWED_HOSTS
    return _Resolved(
        load=deps.load if deps.load is not None else (lambda: load_serving_resources(repo, rules)),
        build=deps.build,
        guard=deps.guard if deps.guard is not None else (lambda: NetworkGuard(allowed)),
        configure=deps.configure if deps.configure is not None else configure_local_models,
        repo=repo,
        rules=rules,
        docs_lock=deps.docs_lock,
        docs_root=deps.docs_root,
    )


def _state(request: Request) -> AppState:
    state: AppState = request.app.state.api
    return state


def _same_path(raw: str, repo: Path) -> bool:
    return Path(raw).expanduser().resolve(strict=False) == repo.expanduser().resolve(strict=False)


def create_app(settings: ApiSettings | None = None, *, deps: Deps | None = None) -> FastAPI:
    """The service, validated now (settings) and loaded in its lifespan (see the docstring)."""
    api_settings = load_api_settings() if settings is None else settings
    resolved = _resolve(Deps() if deps is None else deps)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        os.environ["ORT_DISABLE_TELEMETRY"] = "1"  # before anything could import onnxruntime
        started = time.perf_counter()
        loop = asyncio.get_running_loop()
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="api-heavy")
        guard: NetworkGuard | None = None
        state: AppState | None = None
        app.state.startup_failure = None
        try:
            try:
                token = (
                    read_index_token(api_settings.index_token_file)
                    if api_settings.enable_index and api_settings.index_token_file is not None
                    else None
                )
                resolved.configure()
                guard = resolved.guard()
                guard.__enter__()  # in the event-loop thread, left in the same thread below
                resources = await loop.run_in_executor(executor, resolved.load)
            except LocalStackError as error:
                app.state.startup_failure = exit_code_for(error)
                logger.error(
                    "api.startup_failed",
                    extra={
                        "component": _COMPONENT,
                        "exit_code": int(exit_code_for(error)),
                        "error_type": type(error).__name__,
                    },
                )
                raise
            state = AppState(
                settings=api_settings,
                resources=resources,
                gate=HeavyGate(api_settings.queue_capacity),
                executor=executor,
                guard=guard,
                index_token=token,
                violations_seen=len(guard.violations),
                docs=load_configured_assets(resolved.docs_lock, resolved.docs_root),
            )
            app.state.api = state
            logger.info(
                "api.started",
                extra={
                    "component": _COMPONENT,
                    "duration_ms": round((time.perf_counter() - started) * 1000, 1),
                    "index_enabled": api_settings.enable_index,
                    "queue_capacity": api_settings.queue_capacity,
                },
            )
            yield
        finally:
            executor.shutdown(wait=True, cancel_futures=True)
            if state is not None:
                state.resources.loaded.close()
            if guard is not None:
                guard.__exit__(None, None, None)
            logger.info("api.stopped", extra={"component": _COMPONENT})

    app = FastAPI(
        title=TITLE,
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        telemetry=NO_TELEMETRY,
    )
    _install_errors(app, api_settings)
    app.add_middleware(BodyLimit, max_bytes=api_settings.max_body_bytes)
    app.add_middleware(OriginCheck, trusted=api_settings.trusted_hosts)
    app.add_middleware(HostCheck, trusted=api_settings.trusted_hosts)
    app.add_middleware(AccessLog)  # the last added is the outermost
    _install_routes(app, resolved)
    install_docs(app, lambda request: _state(request).docs)
    return app


def _install_errors(app: FastAPI, settings: ApiSettings) -> None:
    retry = settings.retry_after_s

    def respond(info: ErrorInfo) -> JSONResponse:
        return error_response(info, retry)

    async def on_validation(request: Request, exc: Exception) -> JSONResponse:
        return respond(ApiError("INVALID_REQUEST").info)  # never exc.errors(): it has the input

    async def on_http(request: Request, exc: Exception) -> JSONResponse:
        status = exc.status_code if isinstance(exc, StarletteHTTPException) else 500
        code = {404: "NOT_FOUND", 405: "METHOD_NOT_ALLOWED"}.get(status, "INVALID_REQUEST")
        return respond(ApiError(code).info)

    async def on_api(request: Request, exc: Exception) -> JSONResponse:
        if isinstance(exc, ApiError):
            return respond(exc.info)
        return respond(error_for_exit(ExitCode.UNEXPECTED))  # registered for ApiError only

    async def on_stack(request: Request, exc: Exception) -> JSONResponse:
        if not isinstance(exc, LocalStackError):  # registered for LocalStackError only
            return respond(error_for_exit(ExitCode.UNEXPECTED))
        info = error_for(exc)
        if info.degrades:
            _state(request).mark_degraded(info.code)
        return respond(info)

    async def on_unhandled(request: Request, exc: Exception) -> JSONResponse:
        logger.error(
            "api.unhandled", extra={"component": _COMPONENT, "error_type": type(exc).__name__}
        )
        return respond(error_for_exit(ExitCode.UNEXPECTED))

    app.add_exception_handler(RequestValidationError, on_validation)
    app.add_exception_handler(StarletteHTTPException, on_http)
    app.add_exception_handler(ApiError, on_api)
    app.add_exception_handler(LocalStackError, on_stack)
    app.add_exception_handler(Exception, on_unhandled)  # fixed 500; the scrubbed log keeps the type


def _install_routes(app: FastAPI, resolved: _Resolved) -> None:
    @app.get("/health", response_model=HealthResponse)
    async def health(request: Request) -> HealthResponse:
        state = _state(request)
        status: Literal["ok", "indexing", "degraded"] = "ok"
        if state.degraded:
            status = "degraded"
        elif state.gate.running == "index":
            status = "indexing"
        return HealthResponse(
            status=status, index_loaded=True, index_current=state.resources.loaded.is_current()
        )

    @app.get("/info", response_model=InfoResponse)
    async def info(request: Request) -> InfoResponse:
        from src.retrieval.retriever import RetrievalSettings

        state = _state(request)
        resources = state.resources
        generation = GenerationSettings.from_config()
        digest = getattr(resources.llm, "model_digest", None)
        embedder = resources.loaded.manifest.embedder.digest
        return InfoResponse(
            max_question_chars=generation.max_question_chars,
            modes=list(AnswerMode),
            languages=list(resources.languages),
            deadlines={
                mode: Deadlines(
                    first_token_s=generation.limits(mode).first_token_timeout_s,
                    total_s=generation.limits(mode).total_timeout_s,
                )
                for mode in AnswerMode
            },
            model=generation.model,
            model_digest=digest[:12] if isinstance(digest, str) else None,
            embedder_digest=embedder[:12] if isinstance(embedder, str) else None,
            retrieval_mode=RetrievalSettings.from_config().mode.value,
            index=IndexInfo(
                generation=resources.generation[-8:],
                nodes=len(resources.nodes),
                current=resources.loaded.is_current(),
            ),
            queue_capacity=state.settings.queue_capacity,
            heartbeat_s=state.settings.heartbeat_s,
            index_enabled=state.settings.enable_index,
        )

    @app.post(
        "/ask",
        status_code=200,  # FastAPI's OpenAPI reads it from the route (NdjsonStream takes none)
        response_class=NdjsonStream,
        responses={200: {"content": {MEDIA_TYPE: {}}, "description": "NDJSON events"}},
    )
    async def ask(body: AskRequest, request: Request) -> NdjsonStream:
        state = _state(request)
        if state.degraded:
            raise ApiError("DEGRADED")
        check_question(body.question, GenerationSettings.from_config())  # 2 -> 400, 41 -> 422
        if not state.resources.loaded.is_current():
            raise StaleIndexError("the loaded index generation was replaced by another build")
        ticket = state.gate.admit_ask()  # 429 QUEUE_FULL or 503 INDEXING
        return NdjsonStream(AskRun(state, ticket, body))

    @app.post("/index", response_model=IndexResponse)
    async def index(
        body: IndexRequest,
        request: Request,
        x_index_token: Annotated[str | None, Header()] = None,
    ) -> IndexResponse:
        state = _state(request)
        if not state.settings.enable_index:
            raise ApiError("INDEX_DISABLED")
        if state.index_token is not None and not (
            x_index_token is not None
            and hmac.compare_digest(x_index_token.encode(), state.index_token.encode())
        ):
            raise ApiError("INDEX_FORBIDDEN")
        if body.repo_path is not None and not _same_path(body.repo_path, resolved.repo):
            raise ApiError("REPO_NOT_ALLOWED")
        if state.degraded:
            raise ApiError("DEGRADED")
        if not state.gate.try_start_index():
            raise IndexLockedError("another heavy operation is running")
        loop = asyncio.get_running_loop()
        future = loop.run_in_executor(
            state.executor, rebuild, resolved.repo, resolved.rules, resolved.build, resolved.load
        )
        try:
            rebuilt = await asyncio.shield(future)
            old = state.resources
            state.resources = rebuilt.resources  # swapped only after a complete success
            old.loaded.close()  # nothing reads it: answers are refused while indexing
        finally:
            if future.done():
                state.release()
            else:  # cancelled while the build runs: release only when it really ends
                future.add_done_callback(lambda _: state.release())
        return IndexResponse(
            indexed_files=rebuilt.documents,
            chunks=rebuilt.nodes,
            generation=rebuilt.generation[-8:],
            new_generation=rebuilt.new_generation,
            message=INDEXED,
        )

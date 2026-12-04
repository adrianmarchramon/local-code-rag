"""Phase 6, Step 4: the HTTP surface, as plain ASGI middleware (owner's policies 4 and 5).

From the outside in:

* :class:`AccessLog`: one ``api.request`` event per request with the method, the path without
  its query string, the status and the duration. Never a header, a body or a client address.
* :class:`HostCheck`: the ``Host`` header (port ignored) must be a trusted name: the loopback
  ones plus ``API_TRUSTED_HOSTS``. It defeats DNS rebinding: a page whose name resolves to
  127.0.0.1 still sends its own name. Otherwise 400 ``HOST_NOT_ALLOWED``.
* :class:`OriginCheck`: a request that carries an ``Origin`` header must come from this same
  service (``http://<trusted host>[:port]``); a browser sends it on cross-site requests, so a
  page elsewhere cannot make the service answer or index. Otherwise 403 ``ORIGIN_NOT_ALLOWED``.
* :class:`BodyLimit`: the request body is read up to ``max_body_bytes`` (16 KiB) before the app
  runs, with or without ``Content-Length`` (a chunked body is counted as it arrives); over the
  limit, 413 ``BODY_TOO_LARGE``. Later messages (``http.disconnect``) pass through.

Every refusal is :func:`error_response`'s fixed JSON body; nothing of the request is echoed.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Awaitable, Callable, MutableMapping
from typing import Any, Final

from starlette.responses import JSONResponse

from src.api.errors import ApiError, ErrorInfo

logger = logging.getLogger(__name__)
_COMPONENT: Final = "api"
Scope = MutableMapping[str, Any]
Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]
NO_STORE: Final = {"cache-control": "no-store"}


def error_response(info: ErrorInfo, retry_after_s: int | None = None) -> JSONResponse:
    headers = dict(NO_STORE)
    if info.retry_after and retry_after_s is not None:
        headers["retry-after"] = str(retry_after_s)
    return JSONResponse(info.body(), status_code=info.status, headers=headers)


def _header(scope: Scope, name: bytes) -> str | None:
    for key, value in scope.get("headers", []):
        if key.lower() == name:
            return bytes(value).decode("latin-1")
    return None


def host_name(value: str) -> str:
    """The host part of a ``Host`` header (lower case, without port or IPv6 brackets)."""
    text = value.strip().lower()
    if text.startswith("["):
        return text[1 : text.find("]")] if "]" in text else text
    return text.rsplit(":", 1)[0] if text.count(":") == 1 else text


class AccessLog:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        started = time.perf_counter()
        status: dict[str, int] = {}

        async def watch(message: Message) -> None:
            if message["type"] == "http.response.start":
                status["code"] = int(message["status"])
            await send(message)

        try:
            await self.app(scope, receive, watch)
        finally:
            logger.info(
                "api.request",
                extra={
                    "component": _COMPONENT,
                    "method": scope.get("method"),
                    "path": scope.get("path"),
                    "status": status.get("code"),
                    "duration_ms": round((time.perf_counter() - started) * 1000, 1),
                },
            )


class HostCheck:
    def __init__(self, app: ASGIApp, trusted: frozenset[str]) -> None:
        self.app = app
        self.trusted = trusted

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            host = _header(scope, b"host")
            if host is None or host_name(host) not in self.trusted:
                await error_response(ApiError("HOST_NOT_ALLOWED").info)(scope, receive, send)
                return
        await self.app(scope, receive, send)


class OriginCheck:
    def __init__(self, app: ASGIApp, trusted: frozenset[str]) -> None:
        self.app = app
        self.trusted = trusted

    def allowed(self, origin: str) -> bool:
        scheme, _, rest = origin.strip().lower().partition("://")
        return scheme == "http" and "/" not in rest and host_name(rest) in self.trusted

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            origin = _header(scope, b"origin")
            if origin is not None and not self.allowed(origin):
                await error_response(ApiError("ORIGIN_NOT_ALLOWED").info)(scope, receive, send)
                return
        await self.app(scope, receive, send)


class BodyLimit:
    def __init__(self, app: ASGIApp, max_bytes: int) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        too_large = error_response(ApiError("BODY_TOO_LARGE").info)
        declared = _header(scope, b"content-length")
        malformed = declared is not None and not declared.strip().isdigit()
        if malformed or (declared is not None and int(declared) > self.max_bytes):
            await too_large(scope, receive, send)
            return
        chunks: list[bytes] = []
        size = 0
        while True:
            message = await receive()
            if message["type"] != "http.request":
                await self.app(scope, _replay([], message, receive), send)
                return
            chunk = bytes(message.get("body", b""))
            size += len(chunk)
            if size > self.max_bytes:
                await too_large(scope, receive, send)
                return
            chunks.append(chunk)
            if not message.get("more_body", False):
                break
        await self.app(scope, _replay(chunks, None, receive), send)


def _replay(chunks: list[bytes], pending: Message | None, receive: Receive) -> Receive:
    """The body read so far as one message, then ``pending`` (if any), then the real stream."""
    sent = False

    async def replay() -> Message:
        nonlocal sent, pending
        if not sent:
            sent = True
            if pending is None:
                return {"type": "http.request", "body": b"".join(chunks), "more_body": False}
        if pending is not None:
            message, pending = pending, None
            return message
        return await receive()

    return replay

"""Phase 6, DoD 3: ``/docs`` served from this machine only (owner's F6-P4, F6-C1, F6-C2).

FastAPI's default ``/docs`` makes the browser fetch Swagger UI from a CDN and a favicon from
fastapi.tiangolo.com, and runs an inline script. Here instead:

* the two Swagger UI files (``swagger-ui-bundle.js`` and ``swagger-ui.css`` of
  ``swagger-ui-dist``) are provisioned once by ``make provision-docs-ui`` into
  ``data/docs-ui/<version>/`` (outside git) and pinned in ``config/docs_ui.json`` (version,
  size, sha256). They are read and verified **at every start-up** and served from memory;
* the page (:data:`DOCS_HTML`), its initializer (:data:`INIT_JS`: ``validatorUrl: null``, the
  local ``/openapi.json``, no OAuth redirect, no query configuration) and its favicon
  (:func:`favicon_png`) are this project's own fixed texts: nothing untrusted is interpolated;
* only a closed list of files is served (no directory is mounted), with their content type and
  :data:`SECURITY_HEADERS`: a Content Security Policy that admits no other origin in any
  directive, so the browser itself refuses any request elsewhere;
* when a file is missing or does not match its pin, ``/docs`` is 404 and the start-up logs one
  fixed warning. There is never a fallback to a CDN. ReDoc stays off; ``/openapi.json`` stays.

Pure parts (lock parsing, verification, texts) are separate from the route registration.
"""

from __future__ import annotations

import hashlib
import json
import logging
import struct
import zlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

from src.api.errors import ApiError

logger = logging.getLogger(__name__)
_COMPONENT: Final = "api"
PROJECT_ROOT: Final = Path(__file__).resolve().parents[2]
DEFAULT_LOCK: Final = PROJECT_ROOT / "config" / "docs_ui.json"
DEFAULT_ASSETS_ROOT: Final = PROJECT_ROOT / "data" / "docs-ui"
LOCK_FORMAT: Final = "local-code-rag/docs-ui-lock"
STATIC: Final = "/docs/static/"
SERVED: Final = ("swagger-ui-bundle.js", "swagger-ui.css", "init.js", "favicon.png")
MAX_ASSET_BYTES: Final = 8 * 1024 * 1024

CSP: Final = (
    "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
    "font-src 'self'; connect-src 'self'; manifest-src 'none'; object-src 'none'; "
    "base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
)
SECURITY_HEADERS: Final = {
    "content-security-policy": CSP,
    "x-content-type-options": "nosniff",
    "referrer-policy": "no-referrer",
    "cache-control": "no-store",
}
DOCS_HTML: Final = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>local-code-rag API (local only)</title>
<link rel="stylesheet" href="/docs/static/swagger-ui.css">
<link rel="icon" href="/docs/static/favicon.png" type="image/png">
</head>
<body>
<div id="swagger-ui"></div>
<script src="/docs/static/swagger-ui-bundle.js"></script>
<script src="/docs/static/init.js"></script>
</body>
</html>
"""
INIT_JS: Final = """window.ui = SwaggerUIBundle({
  url: "/openapi.json",
  dom_id: "#swagger-ui",
  layout: "BaseLayout",
  deepLinking: true,
  validatorUrl: null,
  queryConfigEnabled: false,
  presets: [SwaggerUIBundle.presets.apis],
});
"""


def favicon_png() -> bytes:
    """A 16x16 slate-grey PNG built here (no file, no URL): this project's own favicon."""

    def chunk(kind: bytes, data: bytes) -> bytes:
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

    header = struct.pack(">IIBBBBB", 16, 16, 8, 2, 0, 0, 0)  # 8-bit RGB
    rows = b"".join(b"\x00" + bytes((47, 79, 79)) * 16 for _ in range(16))
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(rows, 9))
        + chunk(b"IEND", b"")
    )


_OWN: Final[Mapping[str, tuple[bytes, str]]] = {
    "init.js": (INIT_JS.encode(), "text/javascript; charset=utf-8"),
    "favicon.png": (favicon_png(), "image/png"),
}


@dataclass(frozen=True, slots=True)
class LockedFile:
    name: str
    size: int
    sha256: str
    content_type: str


@dataclass(frozen=True, slots=True)
class DocsLock:
    version: str
    files: tuple[LockedFile, ...]


@dataclass(frozen=True, slots=True)
class DocsAssets:
    """Every file ``/docs`` serves, verified, in memory: ``name -> (bytes, content type)``."""

    files: Mapping[str, tuple[bytes, str]]


def read_lock(path: Path) -> DocsLock:
    """The pinned Swagger UI files (``config/docs_ui.json``); ``ValueError`` if malformed."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or raw.get("format") != LOCK_FORMAT:
        raise ValueError("not a docs-ui lock file")
    files = tuple(
        LockedFile(str(f["name"]), int(f["size"]), str(f["sha256"]), str(f["content_type"]))
        for f in raw["files"]
    )
    names = {f.name for f in files}
    if names != {"swagger-ui-bundle.js", "swagger-ui.css"} or any(
        len(f.sha256) != 64 or f.size <= 0 for f in files
    ):
        raise ValueError("the lock must pin swagger-ui-bundle.js and swagger-ui.css")
    return DocsLock(str(raw["package_version"]), files)


def load_assets(directory: Path, lock: DocsLock) -> tuple[DocsAssets | None, str]:
    """Read and verify the pinned files: (assets, "ok") or (None, "missing" | "mismatch")."""
    files: dict[str, tuple[bytes, str]] = dict(_OWN)
    for pinned in lock.files:
        path = directory / pinned.name
        try:
            if not path.is_file() or path.is_symlink() or path.stat().st_size != pinned.size:
                return None, "missing" if not path.exists() else "mismatch"
            data = path.read_bytes()
        except OSError:
            return None, "missing"
        if len(data) > MAX_ASSET_BYTES or hashlib.sha256(data).hexdigest() != pinned.sha256:
            return None, "mismatch"
        files[pinned.name] = (data, pinned.content_type)
    return DocsAssets(files), "ok"


def load_configured_assets(
    lock_path: Path = DEFAULT_LOCK, assets_root: Path = DEFAULT_ASSETS_ROOT
) -> DocsAssets | None:
    """Start-up: the verified assets, or ``None`` and one fixed warning (no path, no content)."""
    try:
        lock = read_lock(lock_path)
    except (OSError, ValueError, KeyError, TypeError):
        logger.warning("api.docs_unavailable", extra={"component": _COMPONENT, "reason": "lock"})
        return None
    assets, reason = load_assets(assets_root / lock.version, lock)
    if assets is None:
        logger.warning(
            "api.docs_unavailable",
            extra={"component": _COMPONENT, "reason": reason, "version": lock.version},
        )
    else:
        logger.info(
            "api.docs_ready",
            extra={"component": _COMPONENT, "version": lock.version, "files": len(assets.files)},
        )
    return assets


def install_docs(app: FastAPI, assets: Callable[[Request], DocsAssets | None]) -> None:
    """``GET /docs`` and a closed list of ``GET /docs/static/<name>`` routes (no mount)."""

    def not_found() -> JSONResponse:
        info = ApiError("NOT_FOUND").info
        return JSONResponse(info.body(), status_code=info.status, headers=dict(SECURITY_HEADERS))

    async def page(request: Request) -> Response:
        if assets(request) is None:
            return not_found()
        return Response(
            DOCS_HTML, media_type="text/html; charset=utf-8", headers=dict(SECURITY_HEADERS)
        )

    app.add_api_route("/docs", page, methods=["GET"], include_in_schema=False)
    for name in SERVED:

        async def static(request: Request, name: str = name) -> Response:
            found = assets(request)
            if found is None or name not in found.files:
                return not_found()
            body, content_type = found.files[name]
            return Response(body, media_type=content_type, headers=dict(SECURITY_HEADERS))

        app.add_api_route(f"{STATIC}{name}", static, methods=["GET"], include_in_schema=False)

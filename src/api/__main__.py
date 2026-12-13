"""``python -m src.api`` (``make api``): the API on loopback, with the verified index loaded once.

Uvicorn runs with the settings of the owner's policies 4-5 and F6-G1:

* ``host``/``port`` from ``API_HOST``/``API_PORT`` (127.0.0.1:8000; another address only with
  ``API_ALLOW_NON_LOOPBACK=1``), validated before anything is loaded;
* ``loop="asyncio"``: with ``auto`` Uvicorn would pick uvloop (installed through chromadb),
  whose name resolution runs in C, out of the network guard's reach;
* ``log_config=None`` and ``access_log=False``: every record goes through the project's JSON
  formatter, with exception messages scrubbed (:mod:`src.api.logs`); the access event is the
  service's own (method, path, status, duration);
* ``proxy_headers=False`` (no proxy in front; ``X-Forwarded-*`` is never trusted),
  ``server_header=False``, ``ws="none"`` and no reload (a reload would load the model and the
  index again at every edit).

A failed start-up prints ``RESULT: FAIL (exit N NAME)`` and exits with that ``ExitCode``
(35 stale index, 12 missing model, 11 Ollama unreachable, 10 configuration...), no traceback.
Uvicorn itself ends a failed lifespan start-up with ``sys.exit(3)`` (``Server.startup``); when
the lifespan recorded why (``app.state.startup_failure``), that exit is caught and the recorded
code is reported instead (Phase 8 finding H26, docs/decisions.md 20.18).
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, TextIO

from src.api.errors import MESSAGES
from src.api.logs import install as install_scrubber
from src.api.settings import ApiSettings
from src.errors import ConfigurationError
from src.logging_config import configure_logging

if TYPE_CHECKING:
    import uvicorn

_LEVELS = ("warning", "info", "debug")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.api",
        description="Serve the local-code-rag API on loopback (settings: API_* variables).",
    )
    parser.add_argument("--log-level", choices=_LEVELS, default="info")
    return parser


def server_config(app: Any, settings: ApiSettings) -> uvicorn.Config:
    """Uvicorn's settings for the service (see the module docstring); no ``.env`` is read."""
    import uvicorn

    return uvicorn.Config(
        app,
        host=settings.host,
        port=settings.port,
        loop="asyncio",
        http="h11",
        ws="none",
        lifespan="on",
        log_config=None,
        access_log=False,
        proxy_headers=False,
        server_header=False,
        use_colors=False,
        reload=False,
        env_file=None,
        timeout_graceful_shutdown=10,
    )


def _fail(out: TextIO, code: int, name: str) -> int:
    out.write(f"[FAIL] api: {MESSAGES.get(name, MESSAGES['UNEXPECTED'])}\n")
    out.write(f"RESULT: FAIL (exit {code} {name})\n")
    return code


def main(argv: Sequence[str] | None = None, *, stdout: TextIO | None = None) -> int:
    os.environ["ORT_DISABLE_TELEMETRY"] = "1"  # before anything could import onnxruntime
    args = _parser().parse_args(argv)
    out = stdout if stdout is not None else sys.stdout
    configure_logging(getattr(logging, args.log_level.upper()))
    install_scrubber()
    from src.api.settings import load_api_settings
    from src.indexing.build_index import ExitCode

    try:
        settings = load_api_settings()
    except ConfigurationError:
        return _fail(out, int(ExitCode.CONFIGURATION), ExitCode.CONFIGURATION.name)
    import uvicorn

    from src.api.main import create_app

    app = create_app(settings)
    server = uvicorn.Server(server_config(app, settings))
    try:
        server.run()
    except SystemExit:
        # Uvicorn's own exit on a failed start-up; report the code the lifespan recorded.
        if not isinstance(getattr(app.state, "startup_failure", None), ExitCode):
            raise
    failure = getattr(app.state, "startup_failure", None)
    if isinstance(failure, ExitCode):
        return _fail(out, int(failure), failure.name)
    if not server.started:
        return _fail(out, int(ExitCode.UNEXPECTED), ExitCode.UNEXPECTED.name)
    out.write("RESULT: OK (stopped)\n")
    return int(ExitCode.OK)


if __name__ == "__main__":
    raise SystemExit(main())

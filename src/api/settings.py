"""Phase 6, Step 1: the API's own settings, validated when the app is created, never at import.

They live here and not in :mod:`src.config` on purpose: a bad API variable must never break the
CLIs or the evaluation, and nothing here feeds the Phase 5 fingerprint. Every value comes from
an environment variable of the same name (Phase 8 sets them in Docker Compose):

* ``API_HOST`` (default ``127.0.0.1``) is where the service listens. It must be a loopback
  address or ``localhost``; any other value, ``0.0.0.0`` and ``::`` included, needs
  ``API_ALLOW_NON_LOOPBACK=1`` (meant for a container whose port is published on loopback).
* ``API_PORT`` (default ``8000``).
* ``API_ENABLE_INDEX`` (``1`` or unset): ``/index`` is off unless it is ``1``.
* ``API_INDEX_TOKEN_FILE`` (optional): a file with the local token ``/index`` requires; it
  must be a regular file of this user with mode ``0600`` (checked at start-up).
* ``API_TRUSTED_HOSTS`` (optional, comma-separated): ``Host`` header names accepted besides
  the loopback ones; a non-loopback name also needs ``API_ALLOW_NON_LOOPBACK=1``.

The limits (request body, waiting queue, heartbeat, ``Retry-After``) are fixed fields, not
variables. Errors are :class:`~src.errors.ConfigurationError` (exit 10) naming the variable.
"""

from __future__ import annotations

import os
import stat
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

from src.errors import ConfigurationError
from src.network_guard import is_loopback_host

DEFAULT_API_HOST: Final = "127.0.0.1"
DEFAULT_API_PORT: Final = 8000
LOOPBACK_HOST_NAMES: Final = ("127.0.0.1", "localhost", "::1")
MAX_BODY_BYTES: Final = 16 * 1024
QUEUE_CAPACITY: Final = 2  # requests waiting, besides the one being answered (owner's F6-G2.2)
HEARTBEAT_S: Final = 10.0
RETRY_AFTER_S: Final = 30
_FLAG_VALUES: Final = {"1": True, "0": False, "": False}


@dataclass(frozen=True, slots=True)
class ApiSettings:
    """Validated API settings (see the module docstring)."""

    host: str = DEFAULT_API_HOST
    port: int = DEFAULT_API_PORT
    allow_non_loopback: bool = False
    enable_index: bool = False
    index_token_file: Path | None = None
    trusted_hosts: frozenset[str] = field(default_factory=lambda: frozenset(LOOPBACK_HOST_NAMES))
    max_body_bytes: int = MAX_BODY_BYTES
    queue_capacity: int = QUEUE_CAPACITY
    heartbeat_s: float = HEARTBEAT_S
    retry_after_s: int = RETRY_AFTER_S


def _flag(env: Mapping[str, str], name: str) -> bool:
    value = env.get(name, "").strip()
    if value not in _FLAG_VALUES:
        raise ConfigurationError(f"{name} must be 1 or 0 (or unset).")
    return _FLAG_VALUES[value]


def _host(env: Mapping[str, str], allow_non_loopback: bool) -> str:
    host = env.get("API_HOST", DEFAULT_API_HOST).strip()
    if not host:
        raise ConfigurationError("API_HOST is empty.")
    if not is_loopback_host(host) and not allow_non_loopback:
        raise ConfigurationError(
            "API_HOST must be a loopback address (127.0.0.1, ::1 or localhost); another "
            "address, 0.0.0.0 included, needs API_ALLOW_NON_LOOPBACK=1."
        )
    return host


def _port(env: Mapping[str, str]) -> int:
    raw = env.get("API_PORT", str(DEFAULT_API_PORT)).strip()
    if not raw.isdigit() or not 1 <= int(raw) <= 65535:
        raise ConfigurationError("API_PORT must be an integer between 1 and 65535.")
    return int(raw)


def _trusted_hosts(env: Mapping[str, str], host: str, allow_non_loopback: bool) -> frozenset[str]:
    names = {name.strip().lower() for name in env.get("API_TRUSTED_HOSTS", "").split(",")}
    names.discard("")
    for name in names:
        if not is_loopback_host(name) and not allow_non_loopback:
            raise ConfigurationError(
                "API_TRUSTED_HOSTS may name a non-loopback host only with API_ALLOW_NON_LOOPBACK=1."
            )
    return frozenset({*LOOPBACK_HOST_NAMES, *names, host.lower()})


def load_api_settings(env: Mapping[str, str] | None = None) -> ApiSettings:
    """Build validated settings from an environment mapping (``os.environ`` by default)."""
    source = os.environ if env is None else env
    allow = _flag(source, "API_ALLOW_NON_LOOPBACK")
    host = _host(source, allow)
    token = source.get("API_INDEX_TOKEN_FILE", "").strip()
    return ApiSettings(
        host=host,
        port=_port(source),
        allow_non_loopback=allow,
        enable_index=_flag(source, "API_ENABLE_INDEX"),
        index_token_file=Path(token).expanduser() if token else None,
        trusted_hosts=_trusted_hosts(source, host, allow),
    )


def read_index_token(path: Path) -> str:
    """The ``/index`` token: a regular file of this user, mode ``0600``, one non-empty line."""
    try:
        info = path.lstat()
    except OSError:
        raise ConfigurationError("API_INDEX_TOKEN_FILE cannot be read.") from None
    if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid():
        raise ConfigurationError("API_INDEX_TOKEN_FILE must be a regular file of this user.")
    if stat.S_IMODE(info.st_mode) != 0o600:
        raise ConfigurationError("API_INDEX_TOKEN_FILE must have mode 0600.")
    token = path.read_text(encoding="utf-8").strip()
    if not token or "\n" in token:
        raise ConfigurationError("API_INDEX_TOKEN_FILE must hold one non-empty line.")
    return token

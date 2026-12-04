"""Phase 6, Step 5: the chat UI's HTTP client for the local API (standard library and httpx).

It never imports ``src``: everything it needs (limits, modes, languages) comes from ``GET /info``.

* :func:`api_url_from_env`: ``API_URL`` (default ``http://127.0.0.1:8000``) must be plain HTTP
  to a loopback host, with no credentials, path or query; another host needs
  ``API_ALLOW_NON_LOOPBACK=1`` (a container, Phase 8).
* :class:`ApiClient`: ``trust_env=False`` (a proxy variable can never receive the question:
  with ``True``, httpx sends even 127.0.0.1 through ``HTTP_PROXY``, measured),
  ``follow_redirects=False``, a short connect deadline and a read deadline between events
  above the API's heartbeat (a long answer never times out while the API is alive).
* ``ask`` yields typed events from the NDJSON stream. A refused request becomes
  :class:`ApiRefusedError` (its ``code`` and status; the UI shows its own fixed text, never the
  body); an unreachable API :class:`ApiUnavailableError`; a stream that ends without ``final`` or
  ``error`` yields :class:`Cut` (the answer is incomplete).
"""

from __future__ import annotations

import ipaddress
import json
import os
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any, Final, TypeAlias
from urllib.parse import urlsplit

import httpx

DEFAULT_API_URL: Final = "http://127.0.0.1:8000"
CONNECT_S: Final = 5.0
READ_S: Final = 60.0  # between two events; the API sends a heartbeat every 10 s
MAX_ERROR_BODY: Final = 4096


class ApiUnavailableError(Exception):
    """The API cannot be reached (or broke the connection before answering)."""


class ApiRefusedError(Exception):
    """The API refused the request with an error code (the body text is never shown)."""

    def __init__(self, code: str, status: int) -> None:
        super().__init__(code)
        self.code = code
        self.status = status


class ApiConfigError(Exception):
    """``API_URL`` or ``API_ALLOW_NON_LOOPBACK`` is invalid."""


def _loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def api_url_from_env(env: Mapping[str, str] | None = None) -> str:
    """The validated base URL of the API (see the module docstring)."""
    source = os.environ if env is None else env
    raw = source.get("API_URL", DEFAULT_API_URL).strip()
    allow = source.get("API_ALLOW_NON_LOOPBACK", "").strip()
    if allow not in {"", "0", "1"}:
        raise ApiConfigError("API_ALLOW_NON_LOOPBACK must be 1 or 0 (or unset).")
    parts = urlsplit(raw)
    host = (parts.hostname or "").lower()
    if (
        parts.scheme != "http"
        or not host
        or parts.username is not None
        or parts.password is not None
        or parts.path not in {"", "/"}
        or parts.query
        or parts.fragment
    ):
        raise ApiConfigError(
            "API_URL must look like http://127.0.0.1:8000 (no path or credentials)."
        )
    try:
        port = parts.port
    except ValueError:
        raise ApiConfigError("API_URL has an invalid port.") from None
    if not _loopback(host) and allow != "1":
        raise ApiConfigError("API_URL must be a loopback address unless API_ALLOW_NON_LOOPBACK=1.")
    shown = f"[{host}]" if ":" in host else host
    return f"http://{shown}" + (f":{port}" if port is not None else "")


@dataclass(frozen=True, slots=True)
class Source:
    n: int
    file_path: str
    symbol: str | None
    start_line: int
    end_line: int
    score: float | None
    cited: bool


@dataclass(frozen=True, slots=True)
class Result:
    answer: str
    sources: tuple[Source, ...]
    status: str
    warnings: tuple[str, ...]
    is_complete: bool
    mode: str
    retrieval_mode: str | None
    model_digest: str | None
    omitted: int


@dataclass(frozen=True, slots=True)
class Info:
    max_question_chars: int
    modes: tuple[str, ...]
    languages: tuple[str, ...]
    model: str
    retrieval_mode: str
    index_generation: str
    index_nodes: int
    index_current: bool
    heartbeat_s: float
    first_token_s: Mapping[str, float]


@dataclass(frozen=True, slots=True)
class Queued:
    position: int


@dataclass(frozen=True, slots=True)
class Stage:
    name: str  # "retrieving" or "generating"


@dataclass(frozen=True, slots=True)
class Token:
    text: str


@dataclass(frozen=True, slots=True)
class Heartbeat:
    elapsed_s: float


@dataclass(frozen=True, slots=True)
class Finished:
    result: Result


@dataclass(frozen=True, slots=True)
class Failed:
    code: str
    status: int


@dataclass(frozen=True, slots=True)
class Cut:
    """The stream ended without ``final`` or ``error``: whatever arrived is incomplete."""


Event: TypeAlias = Queued | Stage | Token | Heartbeat | Finished | Failed | Cut


def _str(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError("expected a string")
    return value


def _int(value: Any) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError("expected an integer")
    return value


def _opt_str(value: Any) -> str | None:
    return None if value is None else _str(value)


def parse_result(raw: Mapping[str, Any]) -> Result:
    sources = tuple(
        Source(
            n=_int(s["n"]),
            file_path=_str(s["file_path"]),
            symbol=_opt_str(s["symbol"]),
            start_line=_int(s["start_line"]),
            end_line=_int(s["end_line"]),
            score=None if s["score"] is None else float(s["score"]),
            cited=bool(s["cited"]),
        )
        for s in raw["sources"]
    )
    return Result(
        answer=_str(raw["answer"]),
        sources=sources,
        status=_str(raw["status"]),
        warnings=tuple(_str(w) for w in raw["warnings"]),
        is_complete=bool(raw["is_complete"]),
        mode=_str(raw["mode"]),
        retrieval_mode=_opt_str(raw["retrieval_mode"]),
        model_digest=_opt_str(raw["model_digest"]),
        omitted=_int(raw["omitted"]),
    )


def parse_event(line: str | bytes) -> Event | None:
    """One NDJSON line as an event; ``None`` for an unknown kind (forward compatible)."""
    raw = json.loads(line)
    kind = raw.get("event") if isinstance(raw, dict) else None
    if kind == "queued":
        return Queued(_int(raw["position"]))
    if kind in {"retrieving", "generating"}:
        return Stage(kind)
    if kind == "token":
        return Token(_str(raw["text"]))
    if kind == "heartbeat":
        return Heartbeat(float(raw["elapsed_s"]))
    if kind == "final":
        return Finished(parse_result(raw["result"]))
    if kind == "error":
        return Failed(_str(raw["error"]["code"]), _int(raw["status"]))
    return None


def parse_info(raw: Mapping[str, Any]) -> Info:
    return Info(
        max_question_chars=_int(raw["max_question_chars"]),
        modes=tuple(_str(m) for m in raw["modes"]),
        languages=tuple(_str(language) for language in raw["languages"]),
        model=_str(raw["model"]),
        retrieval_mode=_str(raw["retrieval_mode"]),
        index_generation=_str(raw["index"]["generation"]),
        index_nodes=_int(raw["index"]["nodes"]),
        index_current=bool(raw["index"]["current"]),
        heartbeat_s=float(raw["heartbeat_s"]),
        first_token_s={
            _str(mode): float(limits["first_token_s"]) for mode, limits in raw["deadlines"].items()
        },
    )


def _refused(response: httpx.Response) -> ApiRefusedError:
    """The error ``code`` from a bounded JSON body (the text itself is never kept)."""
    body = response.read()[:MAX_ERROR_BODY]
    try:
        code = json.loads(body).get("code")
    except (ValueError, AttributeError):
        code = None
    return ApiRefusedError(code if isinstance(code, str) else "HTTP_ERROR", response.status_code)


class ApiClient:
    def __init__(self, base_url: str, *, transport: httpx.BaseTransport | None = None) -> None:
        self._client = httpx.Client(
            base_url=base_url,
            trust_env=False,
            follow_redirects=False,
            timeout=httpx.Timeout(connect=CONNECT_S, read=READ_S, write=10.0, pool=CONNECT_S),
            transport=transport,
        )

    def close(self) -> None:
        self._client.close()

    def _get(self, path: str) -> Mapping[str, Any]:
        try:
            response = self._client.get(path)
        except httpx.HTTPError:
            raise ApiUnavailableError from None
        if response.status_code != httpx.codes.OK:
            raise _refused(response)
        try:
            data = response.json()
        except ValueError:
            raise ApiUnavailableError from None
        if not isinstance(data, dict):
            raise ApiUnavailableError
        return data

    def info(self) -> Info:
        try:
            return parse_info(self._get("/info"))
        except (KeyError, TypeError, ValueError):
            raise ApiUnavailableError from None

    def ask(self, question: str, mode: str, language: str | None) -> Iterator[Event]:
        """The events of one answer (see the module docstring)."""
        body = {"question": question, "mode": mode, "language": language}
        try:
            with self._client.stream("POST", "/ask", json=body) as response:
                if response.status_code != httpx.codes.OK:
                    raise _refused(response)
                ended = False
                for line in response.iter_lines():
                    if not line.strip():
                        continue
                    try:
                        event = parse_event(line)
                    except (KeyError, TypeError, ValueError):
                        yield Cut()
                        return
                    if event is None:
                        continue
                    yield event
                    if isinstance(event, Finished | Failed):
                        ended = True
                        break
                if not ended:
                    yield Cut()
        except httpx.ConnectError:
            raise ApiUnavailableError from None
        except httpx.HTTPError:
            yield Cut()  # the connection broke mid-answer: incomplete

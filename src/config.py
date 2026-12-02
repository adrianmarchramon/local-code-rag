"""Centralized, validated configuration: the contract later phases import from.

Phases 3-5 do ``from src.config import CODE_MODEL, EMBEDDING_MODEL, OLLAMA_BASE_URL,
REQUEST_TIMEOUT, LLM_CONTEXT_WINDOW``: these module-level constants keep exactly these
names. Each one can be overridden by an environment variable of the same name
(Phase 8 sets ``OLLAMA_BASE_URL=http://ollama:11434`` in Docker Compose).

Values are validated fail-closed at import time, without network access or file reads:

* ``OLLAMA_BASE_URL`` must point to a loopback host (``localhost``, ``127.0.0.0/8``,
  ``::1``), unless its host is listed in ``LOCAL_ALLOWED_HOSTS`` (comma-separated, empty
  by default; meant for the ``ollama`` service in Docker Compose).
* ``CODE_MODEL`` and ``EMBEDDING_MODEL`` cannot be Ollama cloud tags (``:cloud`` or
  ``-cloud``): cloud models process prompts on external servers.
* ``INGEST_IGNORE_FILE`` (Phase 1) is the versioned corpus rules file, in gitignore syntax.
  A relative value is taken relative to this repository's root, not the working
  directory; ``~/`` expands from ``HOME``. Paths are built lexically: whether the file
  exists is checked by the ingestion code that reads it, never here.
* ``REPO_PATH`` (Phase 1) is the repository to index, by default
  ``~/repos/project-to-index``. It must be absolute or start with ``~/`` (a relative path
  would depend on the working directory); ``~`` expands from ``HOME``. Whether it exists
  is checked by the loader, never here.
* ``VECTOR_STORE_DIR`` (Phase 3) is where the persisted index lives, by default
  ``data/vector_store`` under this repository's root (git-ignored). Like
  ``INGEST_IGNORE_FILE``, a relative value is taken relative to the repository root, never
  the working directory, and ``~/`` expands from ``HOME``; nothing is created here.
* ``COLLECTION_NAME`` (Phase 3) names the vector collection: 3-512 characters from
  ``[a-zA-Z0-9._-]``, starting and ending with a letter or digit (Chroma's rule).

An invalid value raises :class:`src.errors.ConfigurationError` with an actionable message.
"""

from __future__ import annotations

import ipaddress
import math
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final
from urllib.parse import urlsplit

from src.errors import ConfigurationError
from src.model_names import is_cloud_model
from src.network_guard import is_loopback_host

# --- Model provisioning: single source of truth (fixed, not overridable by env) ---------
# ollama/Modelfile and the Makefile repeat these literals; unit tests fail if they drift.
# The derived name is separate from CODE_MODEL on purpose: overriding CODE_MODEL must
# never make `make models` overwrite the pulled base model.
CODE_BASE_MODEL: Final = "qwen2.5-coder:7b"  # pulled from the registry: `make pull-models`
CODE_DERIVED_MODEL: Final = "qwen2.5-coder-7b-rag"  # created locally: `make models`
DERIVED_MODEL_NUM_CTX: Final = 16_384  # `PARAMETER num_ctx` in ollama/Modelfile

# --- Defaults of the overridable settings ------------------------------------------------
DEFAULT_OLLAMA_BASE_URL: Final = "http://localhost:11434"
DEFAULT_CODE_MODEL: Final = CODE_DERIVED_MODEL
DEFAULT_EMBEDDING_MODEL: Final = "nomic-embed-text"
DEFAULT_REQUEST_TIMEOUT: Final = 180.0  # seconds; local models are slow on CPU
DEFAULT_LLM_CONTEXT_WINDOW: Final = DERIVED_MODEL_NUM_CTX

# --- Ingestion (Phase 1) -------------------------------------------------------------------
# Lexical only (no resolve/exists/stat): importing this module must not touch the disk.
_PROJECT_ROOT: Final = Path(__file__).absolute().parents[1]
DEFAULT_INGEST_IGNORE_FILE: Final = _PROJECT_ROOT / "config" / "ingest.ignore"
_REPO_UNDER_HOME: Final = ("repos", "project-to-index")  # rag_phase1.md Step 4

# --- Vector index (Phase 3) ----------------------------------------------------------------
DEFAULT_VECTOR_STORE_DIR: Final = _PROJECT_ROOT / "data" / "vector_store"
DEFAULT_COLLECTION_NAME: Final = "code"
_COLLECTION_NAME_RE: Final = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9._-]{1,510}[a-zA-Z0-9]")

# --- Retrieval (Phase 4, Steps 1-4) ----------------------------------------------------------
# The reranker is pinned by repository, revision and per-file size and sha256 (decisions
# F4-P8, F4-P14). scripts/provision_reranker.py downloads exactly these files and the reranker
# refuses to load anything else. No URL lives in src/ (static audit). Both files are Git LFS
# objects whose sha256 is published; their published git blob IDs belong to the LFS pointers.
RERANK_MODEL: Final = "BAAI/bge-reranker-base"
RERANK_REVISION: Final = "2cfc18c9415c912f9d8155881c133215df768a70"


@dataclass(frozen=True, slots=True)
class PinnedFile:
    """One file of the pinned reranker, relative to the model directory, as published."""

    path: str
    size: int
    sha256: str


RERANK_FILES: Final = (
    PinnedFile(
        "onnx/model.onnx",
        1_112_459_588,
        "15b9a8c3da82eddf263df571281166e00e9308fe19d077084b642ebfcaf06d2b",
    ),
    PinnedFile(
        "tokenizer.json",
        17_098_107,
        "9eb652ac4e40cc093272bbbe0f55d521cf67570060227109b5cdc20945a4489e",
    ),
)
RERANK_MAX_LENGTH: Final = 512  # tokens per (query, chunk) pair; max_position_embeddings 514
RERANK_MAX_BATCH: Final = 16  # decision F4-P3
RRF_WEIGHTS: Final = (("vector", 1.0), ("bm25", 1.0))  # decision F4-P6; tuning is Steps 5-7
DEFAULT_RERANK_MODEL_DIR: Final = (
    _PROJECT_ROOT / "data" / "models" / "bge-reranker-base" / RERANK_REVISION
)
DEFAULT_RETRIEVE_TOP_K: Final = 20
DEFAULT_RERANK_TOP_N: Final = 5
DEFAULT_RERANK_BATCH_SIZE: Final = RERANK_MAX_BATCH
DEFAULT_RRF_K: Final = 60
# Phase 4 (Steps 5-7): retrieval modes. The default is decided by the Step 6 ablation on the
# dev split (owner's rule F4-R6); RETRIEVAL_MODE is the explicit, logged switch (F4-P10).
RETRIEVAL_MODES: Final = (
    "vector",
    "bm25",
    "hybrid",
    "vector_rerank",
    "hybrid_rerank",
    "vector_rerank_vote",
    "hybrid_rerank_vote",
)
# Gate 2 (2026-12-01): the dev ablation left only `vector` under rule F4-R6 (every other mode
# regressed some query); the owner kept the rule. The other modes stay selectable.
DEFAULT_RETRIEVAL_MODE: Final = "vector"
# Phase 5 (Steps 1-5): local generation (owner's P1, G1, G2, D13; docs section 17).
DEFAULT_GENERATION_CONTEXT_TOKENS: Final = 1_600  # the snippet block only (G2)
GENERATION_CHARS_PER_TOKEN: Final = 3.0  # conservative estimate; 3.49-3.60 measured on code
GENERATION_MARGIN_TOKENS: Final = 1_024  # system prompt, headers and template overhead
DEFAULT_MAX_QUESTION_CHARS: Final = 2_000  # D13: longer questions are refused (exit 41)
DEFAULT_GENERATION_SEED: Final = 42
# Candidate 2, calibration 1 (owner's OK, 2026-12-03): 384 cut one dev answer with both the
# 7B and the 14B model while nothing was omitted (docs 19.7).
DEFAULT_NUM_PREDICT_EXPLAIN: Final = 640
DEFAULT_NUM_PREDICT_CODE: Final = 768
DEFAULT_FIRST_TOKEN_TIMEOUT_EXPLAIN: Final = 360.0  # seconds (G1)
DEFAULT_FIRST_TOKEN_TIMEOUT_CODE: Final = 480.0
DEFAULT_GENERATION_TIMEOUT_EXPLAIN: Final = 600.0  # seconds, the total deadline (P1)
DEFAULT_GENERATION_TIMEOUT_CODE: Final = 900.0


def _absolute_home(home: str | None) -> Path | None:
    """``home`` as a Path if it is a usable absolute path, else None (lexical only)."""
    candidate = (home or "").strip()
    if not candidate or "\0" in candidate or not Path(candidate).is_absolute():
        return None
    return Path(candidate)


_PROCESS_HOME: Final = _absolute_home(os.environ.get("HOME"))
# Expanded from the HOME of this process when it is imported (a lexical join, no disk
# access). Without a usable HOME it stays unexpanded, and load_settings rejects it unless
# REPO_PATH is set.
DEFAULT_REPO_PATH: Final[Path] = (_PROCESS_HOME or Path("~")).joinpath(*_REPO_UNDER_HOME)

_HOST_LABEL: Final = r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?"
_HOSTNAME_RE: Final = re.compile(rf"{_HOST_LABEL}(?:\.{_HOST_LABEL})*")
_USERINFO_RE: Final = re.compile(r"//[^/@]*@")


@dataclass(frozen=True, slots=True)
class Settings:
    """Validated runtime settings."""

    ollama_base_url: str
    code_model: str
    embedding_model: str
    request_timeout: float
    llm_context_window: int
    local_allowed_hosts: frozenset[str]
    ingest_ignore_file: Path = DEFAULT_INGEST_IGNORE_FILE
    repo_path: Path = DEFAULT_REPO_PATH
    vector_store_dir: Path = DEFAULT_VECTOR_STORE_DIR
    collection_name: str = DEFAULT_COLLECTION_NAME
    # Phase 4 (Steps 1-4)
    retrieve_top_k: int = DEFAULT_RETRIEVE_TOP_K
    rerank_top_n: int = DEFAULT_RERANK_TOP_N
    rerank_batch_size: int = DEFAULT_RERANK_BATCH_SIZE
    rrf_k: int = DEFAULT_RRF_K
    rerank_model_dir: Path = DEFAULT_RERANK_MODEL_DIR
    # Phase 4 (Steps 5-7)
    retrieval_mode: str = DEFAULT_RETRIEVAL_MODE
    # Phase 5 (Steps 1-5)
    generation_context_tokens: int = DEFAULT_GENERATION_CONTEXT_TOKENS
    max_question_chars: int = DEFAULT_MAX_QUESTION_CHARS
    generation_seed: int = DEFAULT_GENERATION_SEED
    num_predict_explain: int = DEFAULT_NUM_PREDICT_EXPLAIN
    num_predict_code: int = DEFAULT_NUM_PREDICT_CODE
    first_token_timeout_explain: float = DEFAULT_FIRST_TOKEN_TIMEOUT_EXPLAIN
    first_token_timeout_code: float = DEFAULT_FIRST_TOKEN_TIMEOUT_CODE
    generation_timeout_explain: float = DEFAULT_GENERATION_TIMEOUT_EXPLAIN
    generation_timeout_code: float = DEFAULT_GENERATION_TIMEOUT_CODE


def load_settings(env: Mapping[str, str]) -> Settings:
    """Build validated settings from an environment mapping (pure: no I/O)."""
    allowed_hosts = _parse_allowed_hosts(env.get("LOCAL_ALLOWED_HOSTS", ""))
    settings = Settings(
        ollama_base_url=_parse_base_url(
            _read(env, "OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL), allowed_hosts
        ),
        code_model=_parse_model(env, "CODE_MODEL", DEFAULT_CODE_MODEL),
        embedding_model=_parse_model(env, "EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
        request_timeout=_parse_positive_float(env, "REQUEST_TIMEOUT", DEFAULT_REQUEST_TIMEOUT),
        llm_context_window=_parse_positive_int(
            env, "LLM_CONTEXT_WINDOW", DEFAULT_LLM_CONTEXT_WINDOW
        ),
        local_allowed_hosts=allowed_hosts,
        ingest_ignore_file=_parse_ingest_ignore_file(env),
        repo_path=_parse_repo_path(env),
        vector_store_dir=_parse_vector_store_dir(env),
        collection_name=_parse_collection_name(env),
        retrieve_top_k=_parse_positive_int(env, "RETRIEVE_TOP_K", DEFAULT_RETRIEVE_TOP_K),
        rerank_top_n=_parse_positive_int(env, "RERANK_TOP_N", DEFAULT_RERANK_TOP_N),
        rerank_batch_size=_parse_batch_size(env),
        rrf_k=_parse_positive_int(env, "RRF_K", DEFAULT_RRF_K),
        rerank_model_dir=_parse_project_path(env, "RERANK_MODEL_DIR", DEFAULT_RERANK_MODEL_DIR),
        retrieval_mode=_parse_choice(
            env, "RETRIEVAL_MODE", DEFAULT_RETRIEVAL_MODE, RETRIEVAL_MODES
        ),
        generation_context_tokens=_parse_positive_int(
            env, "GENERATION_CONTEXT_TOKENS", DEFAULT_GENERATION_CONTEXT_TOKENS
        ),
        max_question_chars=_parse_positive_int(
            env, "MAX_QUESTION_CHARS", DEFAULT_MAX_QUESTION_CHARS
        ),
        generation_seed=_parse_positive_int(env, "GENERATION_SEED", DEFAULT_GENERATION_SEED),
        num_predict_explain=_parse_positive_int(
            env, "NUM_PREDICT_EXPLAIN", DEFAULT_NUM_PREDICT_EXPLAIN
        ),
        num_predict_code=_parse_positive_int(env, "NUM_PREDICT_CODE", DEFAULT_NUM_PREDICT_CODE),
        first_token_timeout_explain=_parse_positive_float(
            env, "FIRST_TOKEN_TIMEOUT_EXPLAIN", DEFAULT_FIRST_TOKEN_TIMEOUT_EXPLAIN
        ),
        first_token_timeout_code=_parse_positive_float(
            env, "FIRST_TOKEN_TIMEOUT_CODE", DEFAULT_FIRST_TOKEN_TIMEOUT_CODE
        ),
        generation_timeout_explain=_parse_positive_float(
            env, "GENERATION_TIMEOUT_EXPLAIN", DEFAULT_GENERATION_TIMEOUT_EXPLAIN
        ),
        generation_timeout_code=_parse_positive_float(
            env, "GENERATION_TIMEOUT_CODE", DEFAULT_GENERATION_TIMEOUT_CODE
        ),
    )
    _check_generation(settings)
    return settings


def _check_generation(settings: Settings) -> None:
    """Phase 5: deadlines in order, and context + question + output + margin < the window."""
    for mode, first, total in (
        ("EXPLAIN", settings.first_token_timeout_explain, settings.generation_timeout_explain),
        ("CODE", settings.first_token_timeout_code, settings.generation_timeout_code),
    ):
        if first > total:
            raise ConfigurationError(
                f"FIRST_TOKEN_TIMEOUT_{mode}={first:g} must not exceed GENERATION_TIMEOUT_{mode}"
                f"={total:g} (seconds)."
            )
    question_tokens = math.ceil(settings.max_question_chars / GENERATION_CHARS_PER_TOKEN)
    output = max(settings.num_predict_explain, settings.num_predict_code)
    needed = (
        settings.generation_context_tokens + question_tokens + output + GENERATION_MARGIN_TOKENS
    )
    if needed >= settings.llm_context_window:
        raise ConfigurationError(
            f"Generation needs {needed} tokens (context {settings.generation_context_tokens} + "
            f"question {question_tokens} + output {output} + margin {GENERATION_MARGIN_TOKENS}), "
            f"not less than LLM_CONTEXT_WINDOW={settings.llm_context_window}: lower "
            "GENERATION_CONTEXT_TOKENS, MAX_QUESTION_CHARS or NUM_PREDICT_*."
        )


def _read(env: Mapping[str, str], name: str, default: object) -> str:
    raw = env.get(name)
    if raw is None:
        return str(default)
    value = raw.strip()
    if not value:
        raise ConfigurationError(
            f"{name} is set but empty. Unset it to use the default ({default!r}) or give it "
            "a value."
        )
    return value


def _redact_userinfo(url: str) -> str:
    return _USERINFO_RE.sub("//***@", url)


def _parse_base_url(raw: str, allowed_hosts: frozenset[str]) -> str:
    name = "OLLAMA_BASE_URL"
    shown = _redact_userinfo(raw)
    expected = (
        f"Expected an http(s) URL with a host and optional port, e.g. {DEFAULT_OLLAMA_BASE_URL!r}."
    )
    try:
        parts = urlsplit(raw)
        has_credentials = parts.username is not None or parts.password is not None
    except ValueError as exc:
        raise ConfigurationError(f"{name}={shown!r} is not a valid URL. {expected}") from exc
    if has_credentials:
        raise ConfigurationError(
            f"{name} must not embed credentials (user:password@host); a local Ollama needs none."
        )
    try:
        _ = parts.port  # reading .port validates it: ValueError if non-numeric or out of range
    except ValueError as exc:
        raise ConfigurationError(f"{name}={shown!r} has an invalid port. {expected}") from exc
    if parts.scheme not in {"http", "https"}:
        raise ConfigurationError(f"{name}={shown!r} must use the http or https scheme.")
    if parts.path not in {"", "/"} or parts.query or parts.fragment:
        raise ConfigurationError(f"{name}={shown!r} must not have a path, query, or fragment.")
    host = parts.hostname
    if not host:
        raise ConfigurationError(f"{name}={shown!r} has no host. {expected}")
    if not (is_loopback_host(host) or host in allowed_hosts):
        raise ConfigurationError(
            f"{name}={shown!r} points to non-loopback host {host!r}; this project only talks "
            f"to a local Ollama. Use {DEFAULT_OLLAMA_BASE_URL!r}, or, for a trusted local "
            "service such as the Docker Compose `ollama` container, add the host to "
            "LOCAL_ALLOWED_HOSTS (e.g. LOCAL_ALLOWED_HOSTS=ollama)."
        )
    return raw.rstrip("/")


def _is_ip_literal(host: str) -> bool:
    try:
        ipaddress.ip_address(host)
    except ValueError:
        return False
    return True


def _parse_allowed_hosts(raw: str) -> frozenset[str]:
    hosts = frozenset(item.strip().lower() for item in raw.split(",") if item.strip())
    for host in sorted(hosts):
        if not (_HOSTNAME_RE.fullmatch(host) or _is_ip_literal(host)):
            raise ConfigurationError(
                f"LOCAL_ALLOWED_HOSTS contains {host!r}, which is not a bare hostname or IP "
                "address. Use a comma-separated list without scheme, port, or path, e.g. "
                "LOCAL_ALLOWED_HOSTS=ollama."
            )
    return hosts


def _parse_model(env: Mapping[str, str], name: str, default: str) -> str:
    value = _read(env, name, default)
    if any(char.isspace() for char in value):
        raise ConfigurationError(f"{name}={value!r} must not contain whitespace.")
    if is_cloud_model(value):
        raise ConfigurationError(
            f"{name}={value!r} is an Ollama cloud model: it would send prompts to external "
            f"servers. Use a local model instead (default: {default!r})."
        )
    return value


def _parse_positive_float(env: Mapping[str, str], name: str, default: float) -> float:
    raw = _read(env, name, default)
    try:
        value = float(raw)
    except ValueError as exc:
        raise ConfigurationError(f"{name}={raw!r} is not a number (seconds).") from exc
    if not math.isfinite(value) or value <= 0:
        raise ConfigurationError(f"{name}={raw!r} must be a finite number greater than 0.")
    return value


def _parse_positive_int(env: Mapping[str, str], name: str, default: int) -> int:
    raw = _read(env, name, default)
    try:
        value = int(raw)
    except ValueError as exc:
        raise ConfigurationError(f"{name}={raw!r} is not an integer (tokens).") from exc
    if value <= 0:
        raise ConfigurationError(f"{name}={raw!r} must be an integer greater than 0.")
    return value


def _parse_choice(env: Mapping[str, str], name: str, default: str, choices: tuple[str, ...]) -> str:
    value = _read(env, name, default)
    if value not in choices:
        raise ConfigurationError(f"{name}={value!r} must be one of {list(choices)}.")
    return value


def _parse_ingest_ignore_file(env: Mapping[str, str]) -> Path:
    name = "INGEST_IGNORE_FILE"
    if env.get(name) is None:
        return DEFAULT_INGEST_IGNORE_FILE
    value = _read(env, name, str(DEFAULT_INGEST_IGNORE_FILE))
    if "\0" in value:
        raise ConfigurationError(f"{name} contains a NUL character; give a valid file path.")
    if value == "~" or value.startswith("~/"):
        home = env.get("HOME", "").strip()
        if not home or not Path(home).is_absolute():
            raise ConfigurationError(
                f"{name}={value!r} starts with '~' but HOME is not an absolute path. Use an "
                "absolute path, or a path relative to the repository root."
            )
        value = home + value[1:]
    elif value.startswith("~"):
        raise ConfigurationError(
            f"{name}={value!r}: '~user' paths are not supported. Use an absolute path, or a "
            "path relative to the repository root."
        )
    path = Path(value)
    return path if path.is_absolute() else _PROJECT_ROOT / path


def _parse_repo_path(env: Mapping[str, str]) -> Path:
    name = "REPO_PATH"
    fix = "Set REPO_PATH to an absolute path, or to one starting with ~/."
    if env.get(name) is None:
        # HOME from the given environment wins; a mapping without HOME (e.g. {}) falls
        # back to the HOME this process had at import time.
        home = _absolute_home(env["HOME"]) if "HOME" in env else _PROCESS_HOME
        if home is None:
            raise ConfigurationError(
                f"{name} is not set and HOME is not an absolute path, so the default "
                f"~/repos/project-to-index cannot be expanded. {fix}"
            )
        return home.joinpath(*_REPO_UNDER_HOME)
    value = _read(env, name, "~/repos/project-to-index")
    if "\0" in value:
        raise ConfigurationError(f"{name} contains a NUL character; give a valid directory path.")
    if value == "~" or value.startswith("~/"):
        user_home = _absolute_home(env.get("HOME"))
        if user_home is None:
            raise ConfigurationError(
                f"{name}={value!r} starts with '~' but HOME is not an absolute path. {fix}"
            )
        value = str(user_home) + value[1:]
    elif value.startswith("~"):
        raise ConfigurationError(f"{name}={value!r}: '~user' paths are not supported. {fix}")
    path = Path(value)
    if not path.is_absolute():
        raise ConfigurationError(
            f"{name}={value!r} is relative, so it would depend on the working directory. {fix}"
        )
    return path


def _parse_vector_store_dir(env: Mapping[str, str]) -> Path:
    name = "VECTOR_STORE_DIR"
    fix = "Use an absolute path, a path starting with ~/, or one relative to the repository root."
    if env.get(name) is None:
        return DEFAULT_VECTOR_STORE_DIR
    value = _read(env, name, str(DEFAULT_VECTOR_STORE_DIR))
    if "\0" in value:
        raise ConfigurationError(f"{name} contains a NUL character. {fix}")
    if value == "~" or value.startswith("~/"):
        home = _absolute_home(env.get("HOME"))
        if home is None:
            raise ConfigurationError(
                f"{name}={value!r} starts with '~' but HOME is not absolute. {fix}"
            )
        value = str(home) + value[1:]
    elif value.startswith("~"):
        raise ConfigurationError(f"{name}={value!r}: '~user' paths are not supported. {fix}")
    path = Path(value)
    return path if path.is_absolute() else _PROJECT_ROOT / path


def _parse_collection_name(env: Mapping[str, str]) -> str:
    value = _read(env, "COLLECTION_NAME", DEFAULT_COLLECTION_NAME)
    if not _COLLECTION_NAME_RE.fullmatch(value):
        raise ConfigurationError(
            f"COLLECTION_NAME={value!r} is not a valid collection name: use 3-512 characters "
            "from [a-zA-Z0-9._-], starting and ending with a letter or digit."
        )
    return value


def _parse_batch_size(env: Mapping[str, str]) -> int:
    value = _parse_positive_int(env, "RERANK_BATCH_SIZE", DEFAULT_RERANK_BATCH_SIZE)
    if value > RERANK_MAX_BATCH:
        raise ConfigurationError(
            f"RERANK_BATCH_SIZE={value} is above {RERANK_MAX_BATCH}, the memory budget (F4-P3)."
        )
    return value


def _parse_project_path(env: Mapping[str, str], name: str, default: Path) -> Path:
    """A path setting: absolute, ``~/``, or relative to the repository root (never the cwd)."""
    fix = "Use an absolute path, a path starting with ~/, or one relative to the repository root."
    if env.get(name) is None:
        return default
    value = _read(env, name, str(default))
    if "\0" in value:
        raise ConfigurationError(f"{name} contains a NUL character. {fix}")
    if value == "~" or value.startswith("~/"):
        home = _absolute_home(env.get("HOME"))
        if home is None:
            raise ConfigurationError(
                f"{name}={value!r} starts with '~' but HOME is not absolute. {fix}"
            )
        value = str(home) + value[1:]
    elif value.startswith("~"):
        raise ConfigurationError(f"{name}={value!r}: '~user' paths are not supported. {fix}")
    path = Path(value)
    return path if path.is_absolute() else _PROJECT_ROOT / path


# Fail-closed validation at import time (the only import-time side effect in this package).
SETTINGS: Final[Settings] = load_settings(os.environ)

OLLAMA_BASE_URL: Final[str] = SETTINGS.ollama_base_url
CODE_MODEL: Final[str] = SETTINGS.code_model
EMBEDDING_MODEL: Final[str] = SETTINGS.embedding_model
REQUEST_TIMEOUT: Final[float] = SETTINGS.request_timeout
LLM_CONTEXT_WINDOW: Final[int] = SETTINGS.llm_context_window
LOCAL_ALLOWED_HOSTS: Final[frozenset[str]] = SETTINGS.local_allowed_hosts
INGEST_IGNORE_FILE: Final[Path] = SETTINGS.ingest_ignore_file
REPO_PATH: Final[Path] = SETTINGS.repo_path
VECTOR_STORE_DIR: Final[Path] = SETTINGS.vector_store_dir
COLLECTION_NAME: Final[str] = SETTINGS.collection_name
# Phase 4 (Steps 1-4)
RETRIEVE_TOP_K: Final[int] = SETTINGS.retrieve_top_k
RERANK_TOP_N: Final[int] = SETTINGS.rerank_top_n
RERANK_BATCH_SIZE: Final[int] = SETTINGS.rerank_batch_size
RRF_K: Final[int] = SETTINGS.rrf_k
RERANK_MODEL_DIR: Final[Path] = SETTINGS.rerank_model_dir
# Phase 4 (Steps 5-7)
RETRIEVAL_MODE: Final[str] = SETTINGS.retrieval_mode
# Phase 5 (Steps 1-5)
GENERATION_CONTEXT_TOKENS: Final[int] = SETTINGS.generation_context_tokens
MAX_QUESTION_CHARS: Final[int] = SETTINGS.max_question_chars
GENERATION_SEED: Final[int] = SETTINGS.generation_seed
NUM_PREDICT_EXPLAIN: Final[int] = SETTINGS.num_predict_explain
NUM_PREDICT_CODE: Final[int] = SETTINGS.num_predict_code
FIRST_TOKEN_TIMEOUT_EXPLAIN: Final[float] = SETTINGS.first_token_timeout_explain
FIRST_TOKEN_TIMEOUT_CODE: Final[float] = SETTINGS.first_token_timeout_code
GENERATION_TIMEOUT_EXPLAIN: Final[float] = SETTINGS.generation_timeout_explain
GENERATION_TIMEOUT_CODE: Final[float] = SETTINGS.generation_timeout_code

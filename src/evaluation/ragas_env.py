"""Phase 7, Steps 2 and 4 (B2): the environment and the loggers of a RAGAS evaluation.

RAGAS and its dependencies (LangChain, LangSmith, ``openai``, ``instructor``, ``datasets``)
act on the environment by themselves: measured in the preparation (``docs/decisions.md``
section 21), RAGAS sends usage analytics unless ``RAGAS_DO_NOT_TRACK=true``, and
``LANGCHAIN_TRACING_V2``/``LANGSMITH_*`` start LangSmith tracing even with the project's own
adapters. So, in this order, before anything imports ``ragas``:

1. :func:`check_inherited` refuses an inherited ``OPENAI_*``, ``LANGCHAIN_*``, ``LANGSMITH_*``
   or ``HF_*`` variable (fail closed; the message names the variables, never their values).
   Nothing is cleaned silently: the owner unsets them, so that what ran is what was asked.
2. :func:`prepare_runtime` writes the evaluation's own values: ``RAGAS_DO_NOT_TRACK=true``,
   ``TQDM_DISABLE=1``, Hugging Face offline, and ``HOME``, ``XDG_*`` and ``HF_HOME`` in a private
   0700 directory. ``src.config`` is imported first, because it reads ``HOME`` when imported
   (the repository path depends on it). If ``ragas`` is already imported, its telemetry state
   is checked instead of assumed.
3. :func:`contain_third_party_loggers` keeps the third-party loggers at WARNING and installs a
   filter on the root handlers that withholds their messages, arguments and exceptions (the
   project's JSON formatter would otherwise print them: ``getMessage()`` and ``exc_message``).

Nothing here imports ``ragas``.
"""

from __future__ import annotations

import importlib
import logging
import os
import sys
from collections.abc import Mapping, MutableMapping
from pathlib import Path
from typing import Final

from src.errors import EvaluationEnvironmentError

FORBIDDEN_PREFIXES: Final = ("OPENAI_", "LANGCHAIN_", "LANGSMITH_", "HF_")
THIRD_PARTY_LOGGERS: Final = (
    "ragas",
    "langchain",
    "langchain_core",
    "langchain_community",
    "langchain_openai",
    "langchain_classic",
    "langgraph",
    "langsmith",
    "instructor",
    "openai",
    "httpx",
    "httpcore",
    "datasets",
    "tqdm",
    "urllib3",
)
# Loggers whose names do not start with a package name (ragas names its tenacity loggers so).
THIRD_PARTY_NAME_PREFIXES: Final = ("TENACITYRetry",)
WITHHELD: Final = "third-party log message withheld (it may carry evaluation content)"
FILTER_NAME: Final = "local-code-rag-third-party"


def forbidden_names(env: Mapping[str, str]) -> list[str]:
    """The inherited variables that are refused, sorted (names only)."""
    return sorted(name for name in env if name.upper().startswith(FORBIDDEN_PREFIXES))


def check_inherited(env: Mapping[str, str]) -> None:
    """Refuse an environment that could reroute or trace the evaluation (step 1)."""
    names = forbidden_names(env)
    if names:
        raise EvaluationEnvironmentError(
            f"unset these variables before a RAGAS evaluation: {', '.join(names)} "
            "(they could send evaluation data elsewhere or change the evaluation)"
        )


def runtime_values(private_home: Path) -> dict[str, str]:
    """The values :func:`prepare_runtime` writes (pure)."""
    return {
        "RAGAS_DO_NOT_TRACK": "true",
        "TQDM_DISABLE": "1",
        "HF_HUB_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "HOME": str(private_home / "home"),
        "XDG_CACHE_HOME": str(private_home / "xdg-cache"),
        "XDG_DATA_HOME": str(private_home / "xdg-data"),
        "XDG_CONFIG_HOME": str(private_home / "xdg-config"),
        "HF_HOME": str(private_home / "hf"),
    }


def prepare_runtime(private_home: Path, env: MutableMapping[str, str] | None = None) -> None:
    """Steps 1 and 2: check the inherited environment, then write the evaluation's own."""
    target = os.environ if env is None else env
    check_inherited(target)
    importlib.import_module("src.config")  # it reads HOME at import: before HOME changes
    values = runtime_values(private_home)
    for key in ("HOME", "XDG_CACHE_HOME", "XDG_DATA_HOME", "XDG_CONFIG_HOME", "HF_HOME"):
        Path(values[key]).mkdir(mode=0o700, parents=True, exist_ok=True)
    target.update(values)
    verify_ragas_telemetry_off(target)


def verify_ragas_telemetry_off(env: Mapping[str, str]) -> None:
    """If ``ragas`` is already imported, its cached analytics switch must be off."""
    if env.get("RAGAS_DO_NOT_TRACK") != "true":
        raise EvaluationEnvironmentError("RAGAS_DO_NOT_TRACK must be true")
    analytics = sys.modules.get("ragas._analytics")
    if analytics is None:
        return
    do_not_track = getattr(analytics, "do_not_track", None)
    if do_not_track is None or do_not_track() is not True:
        raise EvaluationEnvironmentError(
            "ragas was imported with its usage analytics on; start a new process"
        )


class ThirdPartyFilter(logging.Filter):
    """Withhold the message, arguments and exception of third-party records (keep the rest)."""

    def filter(self, record: logging.LogRecord) -> bool:
        if record.name.split(".", 1)[0] in THIRD_PARTY_LOGGERS or record.name.startswith(
            THIRD_PARTY_NAME_PREFIXES
        ):
            record.msg = WITHHELD
            record.args = ()
            record.exc_info = None
            record.exc_text = None
            record.stack_info = None
        return True


def contain_third_party_loggers(root: logging.Logger | None = None) -> None:
    """Step 3 (idempotent): WARNING for the third-party loggers, and the filter on every
    handler of the root logger."""
    for name in THIRD_PARTY_LOGGERS:
        library = logging.getLogger(name)
        if library.level < logging.WARNING:  # NOTSET (0) included
            library.setLevel(logging.WARNING)
    for handler in (root or logging.getLogger()).handlers:
        if not any(getattr(f, "name", None) == FILTER_NAME for f in handler.filters):
            withhold = ThirdPartyFilter(FILTER_NAME)
            handler.addFilter(withhold)

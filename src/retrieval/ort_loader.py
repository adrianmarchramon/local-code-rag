"""Phase 4, Step 3: the only door to ``onnxruntime``, with its telemetry switched off first.

``onnxruntime`` (>= 1.29 on Linux) ships a OneDS telemetry client in native code. Imported
without ``ORT_DISABLE_TELEMETRY=1``, it writes a persistent device ID and an event queue
under ``$XDG_CACHE_HOME/Microsoft/DeveloperTools/.onnxruntime`` and, about 9 s later,
uploads to Microsoft over TLS. ``NetworkGuard`` cannot see it (it only patches Python's
sockets), and ``disable_telemetry_events()`` comes too late (measured; docs/decisions.md
3.3 and 15). The variable must be set before the library initializes.

:func:`load_onnxruntime` therefore *overwrites* the variable with ``"1"`` (never
``setdefault``: a hostile ``ORT_DISABLE_TELEMETRY=0`` must not win) and only then imports
the module, which it marks as fenced. If ``onnxruntime`` is already in ``sys.modules``
without that mark, someone imported it before the switch could act, and the process is
refused with :class:`~src.errors.TelemetryControlError`: its telemetry may be running.

Importing any ``src`` module never imports ``onnxruntime``: only this function does, lazily.
A static test checks that no other file in ``src/``, ``tests/`` or ``scripts/`` imports it
(the one documented exception is the audit's negative-control child).

``onnxruntime`` has no type information (no ``py.typed``), so the module is returned behind
the small protocols below: the reranker uses nothing else.
"""

from __future__ import annotations

import importlib
import logging
import os
import sys
from collections.abc import Mapping, Sequence
from typing import Final, Protocol, cast

import numpy as np
import numpy.typing as npt

from src.errors import TelemetryControlError

logger = logging.getLogger(__name__)

MODULE: Final = "onnxruntime"
ENV_VAR: Final = "ORT_DISABLE_TELEMETRY"
_FENCE: Final = "_local_code_rag_telemetry_fenced"
_ERROR_SEVERITY: Final = 3  # onnxruntime's own logger: errors only, never inputs


class OrtNodeArg(Protocol):
    @property
    def name(self) -> str: ...


class OrtSessionOptions(Protocol):
    enable_profiling: bool
    log_severity_level: int
    intra_op_num_threads: int
    inter_op_num_threads: int


class OrtSession(Protocol):
    def get_inputs(self) -> Sequence[OrtNodeArg]: ...

    def get_outputs(self) -> Sequence[OrtNodeArg]: ...

    def run(
        self, output_names: Sequence[str] | None, input_feed: Mapping[str, npt.NDArray[np.int64]]
    ) -> Sequence[npt.NDArray[np.float32]]: ...


class OrtModule(Protocol):
    """The part of ``onnxruntime`` this project uses."""

    def SessionOptions(self) -> OrtSessionOptions: ...  # noqa: N802 (the library's name)

    def InferenceSession(  # noqa: N802 (the library's name)
        self, path: str, sess_options: OrtSessionOptions, providers: Sequence[str]
    ) -> OrtSession: ...

    def set_default_logger_severity(self, severity: int) -> None: ...

    def get_version_string(self) -> str: ...


def telemetry_switch_is_on() -> bool:
    return os.environ.get(ENV_VAR) == "1"


def load_onnxruntime() -> OrtModule:
    """``onnxruntime``, imported only after its telemetry is disabled (see the docstring)."""
    existing = sys.modules.get(MODULE)
    if existing is not None:
        if getattr(existing, _FENCE, False) is True and telemetry_switch_is_on():
            return cast(OrtModule, existing)
        raise TelemetryControlError(
            "onnxruntime was imported before its telemetry could be disabled, so it may be "
            "uploading events from native code. Import it only through "
            "src.retrieval.ort_loader.load_onnxruntime(), in a fresh process."
        )
    os.environ[ENV_VAR] = "1"
    module = importlib.import_module("onnxruntime")  # the only import of it (static fence)
    if not telemetry_switch_is_on():  # pragma: no cover - only a hostile import hook gets here
        raise TelemetryControlError(f"{ENV_VAR} changed while onnxruntime was being imported")
    setattr(module, _FENCE, True)
    ort = cast(OrtModule, module)
    ort.set_default_logger_severity(_ERROR_SEVERITY)
    logger.info(
        "onnxruntime.loaded",
        extra={"component": "retrieval", "version": ort.get_version_string(), "telemetry": "off"},
    )
    return ort

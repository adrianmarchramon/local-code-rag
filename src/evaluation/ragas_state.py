"""Phase 7, Step 5 (B3): the private, resumable state of one RAGAS evaluation run.

The run directory is private (0700, outside this repository and the indexed one: the checks of
:func:`src.evaluation.generation.prepare_review_dir`, reused) and holds:

* ``manifest.json``: the validity header, in two sections. ``generation`` (written by stage 1):
  the fingerprint of the frozen code and settings, the variant and its effective-settings
  sha256, the golden sha256 and the format version. ``judge`` (written by stage 2): the judge
  configuration and digest, the RAGAS version and the references sha256. Resuming with a
  header that differs is refused, naming the part, never content.
* ``gen/<id>.json``: stage 1 (contains content: the shown answer without its footer and the
  contexts). ``judge/<id>.json``: stage 2 (numbers, causes and durations only).
* ``runtime/``: the private ``HOME``, ``XDG_*`` and ``HF_HOME`` of the run.
* ``progress.json``: per stage, the number of sessions and the first start (a run split over
  several nights keeps its true provenance; the judge's calls are summed from the samples).

Since format version 2 (Steps 6-7) both header sections also carry the harness and protocol
sha256 and the Ollama server version; the judge section names the probe's perturbation and
the digest of the captures it judged, which may come from another run (``--captures-from``,
opened read-only by :func:`open_existing_run`).

Every file is written atomically (0600, a temporary file, ``fsync``, ``os.replace``), so an
interruption leaves either the old file or the new one. A process lock (``flock``) keeps two
runs out of one directory; the kernel releases it when the process dies.
"""

from __future__ import annotations

import fcntl
import json
import os
import stat
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Final

from src.evaluation.generation import UsageProblem, prepare_review_dir, write_private
from src.evaluation.ragas_capture import Capture

RUN_FORMAT: Final = "local-code-rag/ragas-run"
RUN_VERSION: Final = 2
SECTIONS: Final = ("generation", "judge")


class HeaderMismatch(UsageProblem):
    """The run directory was started with other inputs; the message names the parts."""


class RunLocked(UsageProblem):
    """Another evaluation is using the run directory."""


def canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def open_run_dir(directory: Path, forbidden_roots: Sequence[Path]) -> Path:
    """The private run directory with its ``gen``, ``judge`` and ``runtime`` subdirectories."""
    run = prepare_review_dir(directory, forbidden_roots)
    for sub in ("gen", "judge", "runtime"):
        (run / sub).mkdir(mode=0o700, exist_ok=True)
        os.chmod(run / sub, 0o700)
    return run


@contextmanager
def run_lock(run: Path) -> Iterator[None]:
    fd = os.open(run / ".lock", os.O_WRONLY | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0), 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RunLocked("another evaluation is using this run directory") from None
        yield
    finally:
        os.close(fd)


def _read(path: Path) -> dict[str, object] | None:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, json.JSONDecodeError):
        raise HeaderMismatch(f"{path.name} is unreadable; use a new run directory") from None
    if not isinstance(raw, dict):
        raise HeaderMismatch(f"{path.name} is not a JSON object; use a new run directory")
    return raw


def differing_parts(stored: Mapping[str, object], current: Mapping[str, object]) -> list[str]:
    """The keys whose values differ (missing on either side included), sorted."""
    return sorted(
        key
        for key in set(stored) | set(current)
        if canonical(stored.get(key)) != canonical(current.get(key))
    )


def ensure_section(run: Path, section: str, current: Mapping[str, object]) -> None:
    """Write the header section, or refuse if the run was started with another one."""
    if section not in SECTIONS:
        raise ValueError(f"unknown header section {section!r}")
    path = run / "manifest.json"
    manifest = _read(path) or {"format": RUN_FORMAT, "version": RUN_VERSION}
    if manifest.get("format") != RUN_FORMAT or manifest.get("version") != RUN_VERSION:
        raise HeaderMismatch("manifest.json is not a ragas-run header of this version")
    stored = manifest.get(section)
    if isinstance(stored, dict):
        parts = differing_parts(stored, current)
        if parts:
            raise HeaderMismatch(
                f"this run directory was started with another {section} header "
                f"(differs: {', '.join(parts)}); use a new run directory"
            )
        return
    manifest[section] = dict(current)
    write_private(path, json.dumps(manifest, indent=1, sort_keys=True) + "\n")


def open_existing_run(directory: Path, forbidden_roots: Sequence[Path]) -> Path:
    """Another run directory, read-only (``--captures-from``): it must exist, be private
    (0700, a plain directory, outside both repositories) and hold a stage-1 header."""
    target = directory.absolute()
    resolved = target.resolve()
    for root in forbidden_roots:
        if resolved.is_relative_to(root.resolve()):
            raise UsageProblem(
                "--captures-from must be outside this repository and the indexed one"
            )
    try:
        info = target.lstat()
    except FileNotFoundError:
        raise UsageProblem("--captures-from does not exist") from None
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISDIR(info.st_mode):
        raise UsageProblem("--captures-from is not a plain directory")
    if info.st_mode & 0o077:
        raise UsageProblem("--captures-from is not private (0700)")
    if read_section(target, "generation") is None:
        raise UsageProblem("--captures-from has no stage 1")
    return target


def begin_session(run: Path, stage: str, now: str) -> dict[str, object]:
    """Count a new session of ``stage`` and keep the first start; returns the stage's entry."""
    if stage not in SECTIONS:
        raise ValueError(f"unknown stage {stage!r}")
    progress = _read(run / "progress.json") or {}
    entry = progress.get(stage)
    current = dict(entry) if isinstance(entry, dict) else {"sessions": 0, "first_started_utc": now}
    current["sessions"] = int(str(current.get("sessions", 0))) + 1
    progress[stage] = current
    write_private(run / "progress.json", json.dumps(progress, indent=1, sort_keys=True) + "\n")
    return current


def read_progress(run: Path, stage: str) -> dict[str, object]:
    entry = (_read(run / "progress.json") or {}).get(stage)
    return dict(entry) if isinstance(entry, dict) else {}


def read_section(run: Path, section: str) -> dict[str, object] | None:
    manifest = _read(run / "manifest.json")
    value = None if manifest is None else manifest.get(section)
    return value if isinstance(value, dict) else None


def save_capture(run: Path, item: Capture) -> None:
    write_private(run / "gen" / f"{item.id}.json", json.dumps(item.to_dict(), indent=1) + "\n")


def load_capture(run: Path, question_id: str) -> Capture | None:
    raw = _read(run / "gen" / f"{question_id}.json")
    return None if raw is None else Capture.from_dict(raw)


def save_judged(run: Path, question_id: str, body: Mapping[str, object]) -> None:
    write_private(run / "judge" / f"{question_id}.json", json.dumps(body, indent=1) + "\n")


def load_judged(run: Path, question_id: str) -> dict[str, object] | None:
    return _read(run / "judge" / f"{question_id}.json")

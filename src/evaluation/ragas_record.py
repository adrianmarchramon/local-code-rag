"""Phase 7, Steps 1 and 5 (B4): the numeric record of a RAGAS run, and what may be printed.

The record is versionable JSON under ``eval/`` with a name of its own per run (owner's F7-G2):
format and version, ``partial`` (True when it does not cover every eligible question; a partial
record is never presented as complete), the provenance (R13 of ``docs/decisions.md`` section
14.9 and the rest of section 21), the aggregates and, per sample, its ID, split, language,
kind, flags and the four outcomes (a value, or ``null`` and a cause; never a literal ``NaN``,
which is not JSON). Not one word of content. It is never overwritten (``--overwrite`` only
with the owner's OK; the ``Makefile`` never passes it).

:func:`output_lines` is the only text a run prints: aggregates, and per-ID values for the dev
split only. The holdout is shown aggregated, never per ID, not even in an error.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

from src.evaluation.generation import UsageProblem
from src.evaluation.ragas_metrics import SampleRow, aggregates
from src.evaluation.ragas_scoring import METRIC_HALF, METRICS

RECORD_FORMAT: Final = "local-code-rag/ragas-record"
RECORD_VERSION: Final = 2


class RecordExists(UsageProblem):
    """The record path already exists; records are never overwritten."""


def build_record(
    *,
    provenance: Mapping[str, object],
    rows: Sequence[SampleRow],
    eligible_ids: Sequence[str],
) -> dict[str, object]:
    order = {question_id: position for position, question_id in enumerate(eligible_ids)}
    present = {row.id for row in rows}
    missing = [question_id for question_id in eligible_ids if question_id not in present]
    return {
        "format": RECORD_FORMAT,
        "version": RECORD_VERSION,
        "partial": bool(missing),
        "eligible": len(eligible_ids),
        "missing_ids": missing,
        "provenance": dict(provenance),
        "metric_half": dict(METRIC_HALF),
        "aggregates": aggregates(rows),
        "samples": [r.to_dict() for r in sorted(rows, key=lambda r: order.get(r.id, len(order)))],
    }


def render_record(record: Mapping[str, object]) -> str:
    """Canonical JSON (sorted keys); ``allow_nan=False`` refuses a literal NaN."""
    return json.dumps(record, sort_keys=True, ensure_ascii=False, indent=1, allow_nan=False) + "\n"


def write_new(path: Path, record: Mapping[str, object], *, overwrite: bool = False) -> None:
    """Write the record atomically (0644: it is versionable); never over an existing file."""
    if path.exists() and not overwrite:
        raise RecordExists(f"{path.name} already exists: records are never overwritten")
    text = render_record(record)
    temporary = path.with_name(f".{path.name}.tmp")
    fd = os.open(
        temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0), 0o644
    )
    try:
        view = memoryview(text.encode("utf-8"))
        while view:
            view = view[os.write(fd, view) :]
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(temporary, path)


def _metric_line(label: str, group: Mapping[str, Any]) -> str:
    parts = []
    for name in METRICS:
        m = group["metrics"][name]
        mean = "null" if m["mean"] is None else f"{m['mean']:.3f}"
        nan = sum(m["nan_by_cause"].values())
        parts.append(f"{name} {mean} ({m['n_valid']}/{m['n']}, NaN {nan})")
    small = " [small n]" if group.get("small_n") else ""
    return f"{label} n={group['samples']} judged={group['judged']}{small}: " + "; ".join(parts)


def output_lines(record: Mapping[str, Any]) -> list[str]:
    """Aggregates, and dev values per ID; holdout never per ID."""
    agg = record["aggregates"]
    lines = [
        f"record {RECORD_FORMAT} v{RECORD_VERSION}; partial {record['partial']}; "
        f"missing {len(record['missing_ids'])} of {record['eligible']} eligible",
        _metric_line("overall", agg["overall"]),
    ]
    for section in ("by_split", "by_lang", "by_kind", "by_population"):
        for value, group in agg[section].items():
            lines.append(_metric_line(f"{section[3:]} {value}", group))
    excluded = agg["overall"]["excluded"]
    lines.append(f"excluded before RAGAS: {excluded or 'none'}")
    for sample in record["samples"]:
        if sample["split"] != "dev":
            continue
        values = []
        for name in METRICS:
            outcome = sample["metrics"].get(name)
            if outcome is None:
                values.append(f"{name} -")
            elif outcome["value"] is None:
                values.append(f"{name} NaN({outcome['cause']})")
            else:
                values.append(f"{name} {outcome['value']:.3f}")
        tag = sample["exclusion"] or sample["population"]
        lines.append(f"  dev {sample['id']} [{tag}]: " + ", ".join(values))
    return lines

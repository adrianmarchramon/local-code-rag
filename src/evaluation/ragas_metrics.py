"""Phase 7, Steps 2 and 5 (B4): populations, NaN causes and aggregates (pure).

* :func:`population`: every sample is in exactly one population, by precedence ``abstained``
  (an answerable question the system did not answer) > ``cut`` (``is_complete`` False) >
  ``with_warnings`` > ``clean``. The original flags are kept in the record.
* :func:`aggregate`: per metric, ``n`` (samples judged), ``n_valid``, ``mean`` over valid values
  only (``None`` when ``n_valid`` is 0, never 0), and the NaN count by cause. Nothing is
  imputed or dropped silently. Samples excluded before RAGAS (``generation_error``,
  ``no_context``, ``footer_mismatch``, ``context_mismatch``) are counted apart.
* :func:`aggregates`: overall, and by split, language (with the small-n warning), kind and
  population. :data:`src.evaluation.ragas_scoring.METRIC_HALF` says which half of the system
  each metric diagnoses; the interpretation belongs to the report (Step 7, next turn).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Final

from src.evaluation.ragas_capture import Capture
from src.evaluation.ragas_scoring import CAUSES, METRICS, MetricOutcome

POPULATIONS: Final = ("abstained", "cut", "with_warnings", "clean")
SMALL_N: Final = 10


def population(item: Capture) -> str:
    if item.abstained:
        return "abstained"
    if not item.complete:
        return "cut"
    if item.warnings:
        return "with_warnings"
    return "clean"


@dataclass(frozen=True, slots=True)
class SampleRow:
    """One sample of a run: metadata and, if it was judged, its four outcomes (numbers only)."""

    id: str
    split: str
    lang: str
    kind: str
    population: str
    abstained: bool
    complete: bool
    warnings: tuple[str, ...]
    exclusion: str | None
    outcomes: Mapping[str, MetricOutcome] = field(default_factory=dict)
    attempts: int = 1

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "split": self.split,
            "lang": self.lang,
            "kind": self.kind,
            "population": self.population,
            "abstained": self.abstained,
            "complete": self.complete,
            "warnings": list(self.warnings),
            "exclusion": self.exclusion,
            "attempts": self.attempts,
            "metrics": {
                name: self.outcomes[name].to_dict() for name in METRICS if name in self.outcomes
            },
        }


def row_for(item: Capture, outcomes: Mapping[str, MetricOutcome]) -> SampleRow:
    return SampleRow(
        id=item.id,
        split=item.split,
        lang=item.lang,
        kind=item.kind,
        population=population(item),
        abstained=item.abstained,
        complete=item.complete,
        warnings=item.warnings,
        exclusion=item.exclusion,
        outcomes=dict(outcomes),
        attempts=item.attempts,
    )


def aggregate(rows: Sequence[SampleRow]) -> dict[str, object]:
    """Counts and means of one group of rows (see the module docstring)."""
    judged = [r for r in rows if r.exclusion is None]
    exclusions = Counter(r.exclusion for r in rows if r.exclusion is not None)
    metrics: dict[str, object] = {}
    for name in METRICS:
        outcomes = [r.outcomes[name] for r in judged if name in r.outcomes]
        values = [o.value for o in outcomes if o.value is not None]
        causes = Counter(o.cause for o in outcomes if o.cause is not None)
        metrics[name] = {
            "n": len(outcomes),
            "n_valid": len(values),
            "mean": round(sum(values) / len(values), 6) if values else None,
            "nan_by_cause": {cause: causes[cause] for cause in CAUSES if causes[cause]},
        }
    return {
        "samples": len(rows),
        "judged": len(judged),
        "retried": sum(1 for r in rows if r.attempts > 1),
        "excluded": dict(sorted(exclusions.items())),
        "metrics": metrics,
    }


def aggregates(rows: Sequence[SampleRow]) -> dict[str, object]:
    """Overall and per group; a group under :data:`SMALL_N` samples is flagged ``small_n``."""

    def by(attribute: str, values: Sequence[str]) -> dict[str, object]:
        out: dict[str, object] = {}
        for value in values:
            group = [r for r in rows if getattr(r, attribute) == value]
            if group:
                out[value] = {**aggregate(group), "small_n": len(group) < SMALL_N}
        return out

    return {
        "overall": {**aggregate(rows), "small_n": len(rows) < SMALL_N},
        "by_split": by("split", ("dev", "holdout")),
        "by_lang": by("lang", ("en", "es")),
        "by_kind": by("kind", ("explain", "identifier")),
        "by_population": by("population", POPULATIONS),
    }

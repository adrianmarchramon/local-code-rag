"""Phase 7, Steps 2 and 5 (B3): scoring one metric on one sample, with a cause for every NaN.

``ragas`` is not imported here: a :class:`MetricScorer` is injected (the real ones come from
:mod:`src.evaluation.ragas_adapter`, the only module that imports ``ragas``; tests use fakes).
:func:`score_sample_metric` runs one scorer in the main thread and returns a
:class:`MetricOutcome`: a finite value, or ``None`` with a cause:

* ``judge_timeout``, ``judge_invalid_json`` (``cut`` included) and ``judge_schema``: a typed judge
  error, raised, or recorded in the judge's call log and swallowed by the metric;
* ``ragas_internal``: RAGAS refused the input (``ValueError``, e.g. an empty answer);
* ``metric_undefined``: RAGAS returned NaN by its own definition after good judge calls (no
  statements, no classifications: owner's F7-G4);
* ``unexplained``: NaN with no judge call at all (it should never happen; it is counted).

Fail closed: the judge being unavailable (exit 11), a prompt over the window (41) and any
network attempt stop the evaluation. A blocked attempt can surface inside an
``ExceptionGroup`` (measured with ``anyio``) or be swallowed: the guard's count is checked after
every metric.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Final, Protocol

from src.errors import ExternalNetworkAccessError, JudgeOutputError, JudgeTimeoutError
from src.evaluation.judge import JudgeCall, JudgeCallLog, JudgeOutcome

METRICS: Final = ("faithfulness", "answer_relevancy", "context_precision", "context_recall")
METRIC_HALF: Final = {
    "context_precision": "retrieval",
    "context_recall": "retrieval",
    "faithfulness": "generation",
    "answer_relevancy": "generation",
}
CAUSES: Final = (
    "judge_timeout",
    "judge_invalid_json",
    "judge_schema",
    "judge_unavailable",
    "ragas_internal",
    "metric_undefined",
    "unexplained",
)
_OUTCOME_CAUSE: Final = {
    JudgeOutcome.TIMEOUT: "judge_timeout",
    JudgeOutcome.INVALID_JSON: "judge_invalid_json",
    JudgeOutcome.CUT: "judge_invalid_json",
    JudgeOutcome.SCHEMA: "judge_schema",
    JudgeOutcome.UNAVAILABLE: "judge_unavailable",
}


@dataclass(frozen=True, slots=True)
class Sample:
    """What the four metrics read; every field but the ID is content (never in a repr)."""

    id: str
    question: str = field(repr=False)
    response: str = field(repr=False)
    contexts: tuple[str, ...] = field(repr=False)
    reference: str = field(repr=False)


class MetricScorer(Protocol):
    """One RAGAS metric with the local judge: a value in [0, 1], NaN, or a typed error."""

    @property
    def name(self) -> str: ...

    def score(self, sample: Sample) -> float: ...


@dataclass(frozen=True, slots=True)
class MetricOutcome:
    value: float | None
    cause: str | None
    calls: int
    seconds: float

    def to_dict(self) -> dict[str, object]:
        return {
            "value": self.value,
            "cause": self.cause,
            "calls": self.calls,
            "seconds": self.seconds,
        }


def classify(
    value: float | None, raised: str | None, calls: Sequence[JudgeCall]
) -> tuple[float | None, str | None]:
    """The value, or None and its cause (see the module docstring)."""
    if raised is not None:
        return None, raised
    if value is not None and math.isfinite(value):
        return value, None
    failures = [call for call in calls if call.outcome is not JudgeOutcome.OK]
    if failures:
        return None, _OUTCOME_CAUSE[failures[0].outcome]
    if calls:
        return None, "metric_undefined"
    return None, "unexplained"


def score_sample_metric(
    scorer: MetricScorer,
    sample: Sample,
    *,
    log: JudgeCallLog,
    violations: Callable[[], int],
    clock: Callable[[], float] = time.monotonic,
) -> MetricOutcome:
    """Run one metric on one sample (see the module docstring)."""
    mark, before, started = log.mark(), violations(), clock()
    value: float | None = None
    raised: str | None = None
    try:
        value = scorer.score(sample)
    except JudgeTimeoutError:
        raised = "judge_timeout"
    except JudgeOutputError as error:
        raised = "judge_schema" if error.kind == JudgeOutcome.SCHEMA.value else "judge_invalid_json"
    except ValueError:
        raised = "ragas_internal"
    except BaseExceptionGroup as group:
        blocked = group.subgroup(ExternalNetworkAccessError)
        if blocked is not None:
            first = blocked.exceptions[0]
            while isinstance(first, BaseExceptionGroup):
                first = first.exceptions[0]
            raise first from None
        raise
    if violations() != before:
        raise ExternalNetworkAccessError("a call during a metric", "recorded by the network guard")
    calls = log.since(mark)
    value, cause = classify(value, raised, calls)
    return MetricOutcome(value, cause, len(calls), round(clock() - started, 3))

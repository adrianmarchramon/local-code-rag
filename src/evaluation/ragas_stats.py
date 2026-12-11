"""Phase 7, Step 6 (B3): paired differences and their percentile bootstrap (pure, stdlib only).

Everything is deterministic: the bootstrap draws from ``random.Random(seed)`` (stable within
the locked Python), the percentiles are nearest-rank with exact fractions (no float drift at
the 2.5 % boundary), and every number returned is rounded to the protocol's decimals.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

from src.evaluation.ragas_protocol import DECIMALS


def mean(values: Sequence[float]) -> float | None:
    return round(math.fsum(values) / len(values), DECIMALS) if values else None


def median(values: Sequence[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return round(ordered[middle], DECIMALS)
    return round((ordered[middle - 1] + ordered[middle]) / 2, DECIMALS)


def nearest_rank(ordered: Sequence[float], fraction: Fraction) -> float:
    """The nearest-rank percentile of an ascending sequence (``fraction`` in (0, 1])."""
    rank = max(1, math.ceil(fraction * len(ordered)))
    return ordered[rank - 1]


def bootstrap_ci(
    deltas: Sequence[float], *, resamples: int, seed: int, level: float
) -> tuple[float | None, float | None]:
    """The percentile interval of the mean of ``deltas``, resampling them with replacement."""
    if not deltas:
        return None, None
    rng = random.Random(seed)  # noqa: S311  # a statistical resample, not a secret
    n = len(deltas)
    means = sorted(
        math.fsum(deltas[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples)
    )
    exact = Fraction(str(level))
    low = nearest_rank(means, (1 - exact) / 2)
    high = nearest_rank(means, (1 + exact) / 2)
    return round(low, DECIMALS), round(high, DECIMALS)


@dataclass(frozen=True, slots=True)
class PairedSummary:
    """The paired differences of one metric (variant minus baseline), numbers only."""

    pairs: int
    mean_delta: float | None
    median_delta: float | None
    ci_low: float | None
    ci_high: float | None
    better: int
    worse: int
    equal: int

    def to_dict(self) -> dict[str, object]:
        return {
            "pairs": self.pairs,
            "mean_delta": self.mean_delta,
            "median_delta": self.median_delta,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "better": self.better,
            "worse": self.worse,
            "equal": self.equal,
        }


def summarize(deltas: Sequence[float], *, resamples: int, seed: int, level: float) -> PairedSummary:
    rounded = [round(d, DECIMALS) for d in deltas]
    low, high = bootstrap_ci(rounded, resamples=resamples, seed=seed, level=level)
    return PairedSummary(
        pairs=len(rounded),
        mean_delta=mean(rounded),
        median_delta=median(rounded),
        ci_low=low,
        ci_high=high,
        better=sum(1 for d in rounded if d > 0),
        worse=sum(1 for d in rounded if d < 0),
        equal=sum(1 for d in rounded if d == 0),
    )

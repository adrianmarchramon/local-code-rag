"""Phase 7, Step 6 (B1): the pre-registered protocol of the comparison, as constants (pure).

Written in ``docs/decisions.md`` section 21 before any real run and committed by the owner
before measuring; a test fails if section 21 and :data:`PROTOCOL` differ. Its sha256
(:func:`protocol_sha256`) goes into every run header and record: a threshold changed after a
measurement breaks the comparison instead of silently re-deciding it.

The rule (owner's F7-C1 and the regression answer of 2026-12-11), applied by :func:`decide`:

* primary metric ``context_recall``; guardrail ``faithfulness``; ``context_precision`` and
  ``answer_relevancy`` descriptive only;
* the estimand is the mean paired difference, variant minus baseline, over the eligible
  questions valid in both arms; its interval is a percentile bootstrap that resamples
  questions (:data:`BOOTSTRAP_RESAMPLES` draws, seed :data:`BOOTSTRAP_SEED`, level
  :data:`CI_LEVEL`);
* the threshold of a metric is ``max(MIN_EFFECT, noise)``, its noise measured by the probe;
* verdicts, exclusive and in this order: ``inconclusive`` (fewer than :data:`MIN_PAIRS` valid
  pairs in the primary or the guardrail, or the noise of either unmeasured), ``regression``
  (the guardrail falls below minus its threshold, or the primary falls by its threshold or
  more with the upper bound of its interval below 0), ``improvement`` (the primary rises by
  its threshold or more with the lower bound of its interval above 0),
  ``no_demonstrated_improvement`` (anything else).

The probe (owner's F7-C2): the first :data:`PROBE_QUESTIONS` eligible dev questions in the
golden file's order (:func:`probe_ids`), their baseline captures judged again on
:data:`PROBE_METRICS` under :data:`PROBE_METHOD`; the noise of a metric is the mean absolute
difference from the baseline over the probe pairs valid in both.
"""

from __future__ import annotations

import enum
import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final

PROTOCOL_VERSION: Final = 1
PROTOCOL_FIXED_UTC: Final = "2026-12-11T15:00:00Z"
HYPOTHESIS_DECLARED_UTC: Final = "2026-12-04"
VARIANT_NAME: Final = "topn8-ctx3200"
PRIMARY: Final = "context_recall"
GUARDRAIL: Final = "faithfulness"
DESCRIPTIVE: Final = ("context_precision", "answer_relevancy")
MIN_EFFECT: Final = 0.05
MIN_PAIRS: Final = 15
CI_LEVEL: Final = 0.95
BOOTSTRAP_RESAMPLES: Final = 10_000
BOOTSTRAP_SEED: Final = 20261204
DECIMALS: Final = 6
CEILING: Final = 0.90
NAN_UNRELIABLE_SHARE: Final = 0.20
PROBE_QUESTIONS: Final = 3
PROBE_METRICS: Final = (GUARDRAIL, PRIMARY)
# "seed" (another judge seed) or "reverse_contexts" (the contexts reversed); measured on
# 2026-12-11 (section 21.13): another seed changed 1 of 6 judge outputs, so the seed (F7-C2).
PROBE_METHOD: Final[str] = "seed"
PROBE_SEED: Final = 7


class Verdict(enum.StrEnum):
    INCONCLUSIVE = "inconclusive"
    REGRESSION = "regression"
    IMPROVEMENT = "improvement"
    NO_DEMONSTRATED_IMPROVEMENT = "no_demonstrated_improvement"


PROTOCOL: Final[Mapping[str, object]] = {
    "version": PROTOCOL_VERSION,
    "fixed_utc": PROTOCOL_FIXED_UTC,
    "hypothesis": {
        "declared_utc": HYPOTHESIS_DECLARED_UTC,
        "variant": VARIANT_NAME,
        "expect": "context_recall up, faithfulness not down",
    },
    "estimand": "mean paired difference, variant minus baseline, over the eligible questions",
    "primary": PRIMARY,
    "guardrail": GUARDRAIL,
    "descriptive": list(DESCRIPTIVE),
    "min_effect": MIN_EFFECT,
    "min_pairs": MIN_PAIRS,
    "ci_level": CI_LEVEL,
    "bootstrap": {
        "method": "percentile, nearest rank",
        "unit": "question",
        "resamples": BOOTSTRAP_RESAMPLES,
        "seed": BOOTSTRAP_SEED,
    },
    "decimals": DECIMALS,
    "verdict_order": [v.value for v in Verdict],
    "ceiling": CEILING,
    "nan_unreliable_share": NAN_UNRELIABLE_SHARE,
    "probe": {
        "questions": PROBE_QUESTIONS,
        "rule": "the first eligible dev questions in the golden file's order",
        "metrics": list(PROBE_METRICS),
        "method": PROBE_METHOD,
        "seed": PROBE_SEED,
        "noise": "mean absolute difference from the baseline over the probe pairs valid in both",
    },
}


def canonical_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def protocol_sha256() -> str:
    return hashlib.sha256(canonical_json(PROTOCOL).encode("utf-8")).hexdigest()


def probe_ids(eligible: Sequence[tuple[str, str]]) -> list[str]:
    """The probe's questions: the first :data:`PROBE_QUESTIONS` dev IDs of ``(id, split)``
    pairs given in the golden file's order."""
    return [question_id for question_id, split in eligible if split == "dev"][:PROBE_QUESTIONS]


def perturb_contexts(contexts: Sequence[str]) -> tuple[str, ...]:
    """The probe's deterministic perturbation: the same contexts in reverse order."""
    return tuple(reversed(contexts))


def threshold(noise: float) -> float:
    return round(max(MIN_EFFECT, noise), DECIMALS)


@dataclass(frozen=True, slots=True)
class Evidence:
    """One metric of a comparison: valid pairs, mean paired difference, its interval and the
    probe's noise (``None`` when unmeasured)."""

    pairs: int
    mean_delta: float | None
    ci_low: float | None
    ci_high: float | None
    noise: float | None


def decide(primary: Evidence, guardrail: Evidence) -> tuple[Verdict, str]:
    """The verdict and its reason, by the rule of the module docstring (in that order)."""
    for name, evidence in ((PRIMARY, primary), (GUARDRAIL, guardrail)):
        if evidence.pairs < MIN_PAIRS or evidence.mean_delta is None:
            return Verdict.INCONCLUSIVE, f"{name}: {evidence.pairs} valid pairs (< {MIN_PAIRS})"
        if evidence.noise is None or not math.isfinite(evidence.noise):
            return Verdict.INCONCLUSIVE, f"{name}: the probe measured no noise"
    delta_p = round(primary.mean_delta or 0.0, DECIMALS)
    delta_g = round(guardrail.mean_delta or 0.0, DECIMALS)
    t_primary, t_guardrail = threshold(primary.noise or 0.0), threshold(guardrail.noise or 0.0)
    if delta_g < -t_guardrail:
        return Verdict.REGRESSION, f"{GUARDRAIL} fell below -{t_guardrail}"
    if delta_p <= -t_primary and primary.ci_high is not None and primary.ci_high < 0:
        return Verdict.REGRESSION, f"{PRIMARY} fell by {t_primary} or more; interval below 0"
    if delta_p >= t_primary and primary.ci_low is not None and primary.ci_low > 0:
        return Verdict.IMPROVEMENT, f"{PRIMARY} rose by {t_primary} or more; interval above 0"
    return Verdict.NO_DEMONSTRATED_IMPROVEMENT, (
        f"{PRIMARY} did not rise by {t_primary} or more with an interval above 0"
    )

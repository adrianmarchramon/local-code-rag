"""Phase 7, Step 6 (B1/B3): the pre-registered protocol, the statistics and the verdict rule.

Hermetic and pure. The statistics are checked against cases computed by hand; every branch of
the verdict and its boundaries; the protocol's hash moves with any constant; section 21 of
``docs/decisions.md`` carries the same protocol as the code (a test fails if they differ).
"""

from __future__ import annotations

import json
import re
from fractions import Fraction
from pathlib import Path

import pytest

from src.evaluation import ragas_protocol as protocol
from src.evaluation.ragas_protocol import (
    MIN_PAIRS,
    PROTOCOL,
    Evidence,
    Verdict,
    decide,
    perturb_contexts,
    probe_ids,
    protocol_sha256,
)
from src.evaluation.ragas_stats import bootstrap_ci, mean, median, nearest_rank, summarize

ROOT = Path(__file__).resolve().parents[1]


# --- statistics, by hand ---------------------------------------------------------------------


def test_mean_and_median_by_hand() -> None:
    assert mean([0.1, 0.2, 0.6]) == 0.3
    assert mean([]) is None
    assert median([0.5, 0.1, 0.3]) == 0.3
    assert median([0.4, 0.1, 0.3, 0.2]) == 0.25
    assert median([]) is None


def test_nearest_rank_is_exact_at_the_boundaries() -> None:
    ordered = [float(i) for i in range(1, 10_001)]
    # 2.5 % of 10,000 is rank 250 exactly (no float drift to 251)
    assert nearest_rank(ordered, (1 - Fraction("0.95")) / 2) == 250.0
    assert nearest_rank(ordered, (1 + Fraction("0.95")) / 2) == 9750.0
    assert nearest_rank([7.0], Fraction(1, 40)) == 7.0


def test_bootstrap_of_a_constant_is_that_constant() -> None:
    assert bootstrap_ci([0.2] * 18, resamples=1000, seed=1, level=0.95) == (0.2, 0.2)
    assert bootstrap_ci([], resamples=1000, seed=1, level=0.95) == (None, None)


def test_bootstrap_is_deterministic_and_seed_dependent() -> None:
    deltas = [0.0, 0.1, -0.05, 0.25, 0.3, 0.0, 0.15, -0.1, 0.2, 0.05]
    first = bootstrap_ci(deltas, resamples=2000, seed=20261204, level=0.95)
    assert first == bootstrap_ci(deltas, resamples=2000, seed=20261204, level=0.95)
    assert first != bootstrap_ci(deltas, resamples=2000, seed=1, level=0.95)
    low, high = first
    assert low is not None
    assert high is not None
    assert min(deltas) <= low < mean(deltas) < high <= max(deltas)  # type: ignore[operator]


def test_bootstrap_of_two_values_by_hand() -> None:
    # resample means of [0, 1] (n = 2) are 0, 0.5 or 1; with 4,000 draws both tails are hit
    low, high = bootstrap_ci([0.0, 1.0], resamples=4000, seed=3, level=0.95)
    assert (low, high) == (0.0, 1.0)


def test_summary_counts_better_worse_equal() -> None:
    s = summarize([0.1, -0.2, 0.0, 0.0, 0.3], resamples=500, seed=1, level=0.95)
    assert (s.pairs, s.better, s.worse, s.equal) == (5, 2, 1, 2)
    assert s.mean_delta == 0.04
    assert s.median_delta == 0.0


# --- the verdict rule ------------------------------------------------------------------------


def ev(
    delta: float, low: float, high: float, *, pairs: int = 18, noise: float | None = 0.0
) -> Evidence:
    return Evidence(pairs=pairs, mean_delta=delta, ci_low=low, ci_high=high, noise=noise)


GOOD_GUARDRAIL = ev(0.0, -0.02, 0.02)


def test_improvement_needs_the_threshold_and_an_interval_above_zero() -> None:
    assert decide(ev(0.05, 0.01, 0.09), GOOD_GUARDRAIL)[0] is Verdict.IMPROVEMENT
    assert (
        decide(ev(0.049999, 0.01, 0.09), GOOD_GUARDRAIL)[0] is Verdict.NO_DEMONSTRATED_IMPROVEMENT
    )
    assert decide(ev(0.2, 0.0, 0.4), GOOD_GUARDRAIL)[0] is Verdict.NO_DEMONSTRATED_IMPROVEMENT
    assert decide(ev(0.2, 0.001, 0.4), GOOD_GUARDRAIL)[0] is Verdict.IMPROVEMENT


def test_the_noise_raises_the_threshold() -> None:
    assert decide(ev(0.06, 0.01, 0.1, noise=0.07), GOOD_GUARDRAIL)[0] is (
        Verdict.NO_DEMONSTRATED_IMPROVEMENT
    )
    assert decide(ev(0.07, 0.01, 0.1, noise=0.07), GOOD_GUARDRAIL)[0] is Verdict.IMPROVEMENT


def test_guardrail_regression_at_its_boundary() -> None:
    primary = ev(0.2, 0.1, 0.3)
    assert decide(primary, ev(-0.05, -0.1, 0.0))[0] is Verdict.IMPROVEMENT  # -0.05 is allowed
    assert decide(primary, ev(-0.050001, -0.1, 0.0))[0] is Verdict.REGRESSION
    assert decide(primary, ev(-0.06, -0.1, 0.0, noise=0.08))[0] is Verdict.IMPROVEMENT


def test_primary_regression_needs_the_threshold_and_an_interval_below_zero() -> None:
    assert decide(ev(-0.05, -0.09, -0.01), GOOD_GUARDRAIL)[0] is Verdict.REGRESSION
    assert decide(ev(-0.05, -0.09, 0.0), GOOD_GUARDRAIL)[0] is Verdict.NO_DEMONSTRATED_IMPROVEMENT
    assert decide(ev(-0.04, -0.09, -0.01), GOOD_GUARDRAIL)[0] is (
        Verdict.NO_DEMONSTRATED_IMPROVEMENT
    )


def test_inconclusive_comes_first() -> None:
    few = ev(0.3, 0.2, 0.4, pairs=MIN_PAIRS - 1)
    assert decide(few, GOOD_GUARDRAIL)[0] is Verdict.INCONCLUSIVE
    assert decide(ev(0.3, 0.2, 0.4), ev(-0.5, -0.6, -0.4, pairs=MIN_PAIRS - 1))[0] is (
        Verdict.INCONCLUSIVE
    )
    assert decide(ev(0.3, 0.2, 0.4, noise=None), GOOD_GUARDRAIL)[0] is Verdict.INCONCLUSIVE
    assert decide(ev(0.3, 0.2, 0.4), ev(0.0, -0.1, 0.1, noise=None))[0] is Verdict.INCONCLUSIVE
    assert decide(ev(0.3, 0.2, 0.4, pairs=MIN_PAIRS), GOOD_GUARDRAIL)[0] is Verdict.IMPROVEMENT


def test_regression_comes_before_improvement() -> None:
    assert decide(ev(0.3, 0.2, 0.4), ev(-0.2, -0.3, -0.1))[0] is Verdict.REGRESSION


def test_the_verdict_order_is_the_protocol_order() -> None:
    assert [v.value for v in Verdict] == PROTOCOL["verdict_order"]


# --- probe -----------------------------------------------------------------------------------


def test_probe_ids_are_the_first_dev_questions_in_order() -> None:
    eligible = [("h1", "holdout"), ("d1", "dev"), ("d2", "dev"), ("h2", "holdout"), ("d3", "dev"),
                ("d4", "dev")]  # fmt: skip
    assert probe_ids(eligible) == ["d1", "d2", "d3"]
    assert probe_ids([("d1", "dev")]) == ["d1"]


def test_the_perturbation_is_deterministic() -> None:
    assert perturb_contexts(("a", "b", "c")) == ("c", "b", "a")
    assert perturb_contexts(("a",)) == ("a",)


# --- the protocol's hash and section 21 ------------------------------------------------------


def test_the_hash_moves_with_any_constant(monkeypatch: pytest.MonkeyPatch) -> None:
    original = protocol_sha256()
    changed = dict(PROTOCOL)
    changed["min_effect"] = 0.04
    monkeypatch.setattr(protocol, "PROTOCOL", changed)
    assert protocol_sha256() != original


def test_section_21_carries_the_protocol_of_the_code() -> None:
    text = (ROOT / "docs" / "decisions.md").read_text(encoding="utf-8")
    blocks = re.findall(
        r"<!-- protocol:begin -->\n```json\n(.*?)\n```\n<!-- protocol:end -->", text, re.S
    )
    assert len(blocks) == 1, "section 21 must carry exactly one protocol block"
    assert json.loads(blocks[0]) == json.loads(json.dumps(PROTOCOL))
    assert protocol_sha256() in text

"""Phase 7, Step 6 (B3): ``ragas-compare``: the comparability gate, the pairs and the verdict.

Hermetic: synthetic numeric records (``tests/ragas_records.py``). Every part of the gate is
refused on its own and named; NaN and exclusions in one arm are counted, never dropped; the
verdict is the protocol's; the holdout never appears per ID in the printed lines.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from ragas_records import (
    BASELINE_SETTINGS,
    DEV,
    ELIGIBLE,
    HOLDOUT,
    VARIANT_NAME,
    VARIANT_SETTINGS,
    baseline_record,
    noise_record,
    per_metric,
    rows,
    variant_record,
)

from src.evaluation.ragas_compare import (
    SHARED,
    NotComparable,
    check_comparable,
    compare,
    output_lines,
)
from src.evaluation.ragas_protocol import MIN_PAIRS, PRIMARY, PROBE_SEED
from src.evaluation.ragas_scoring import METRICS

RISE = [0.10, 0.05, 0.15, 0.10, 0.20, 0.05, 0.10, 0.00, 0.15, 0.10, 0.05, 0.10, 0.20, 0.10,
        0.05, 0.15, 0.10, 0.05]  # fmt: skip  # mean 0.1, every resample above 0


def rising(deltas: list[float], metric: str = PRIMARY) -> dict[str, dict[str, float | None]]:
    values = per_metric()
    for question_id, delta in zip(ELIGIBLE, deltas, strict=True):
        values[question_id][metric] = round(0.6 + delta, 6)
    return values


def gate(baseline: dict[str, Any], variant: dict[str, Any], noise: dict[str, Any]) -> None:
    check_comparable(
        baseline,
        variant,
        noise,
        baseline_settings_sha256=BASELINE_SETTINGS,
        variant_settings_sha256=VARIANT_SETTINGS,
        variant_name=VARIANT_NAME,
    )


def test_a_clear_rise_is_an_improvement() -> None:
    base, var, noise = baseline_record(), variant_record(rows(rising(RISE))), noise_record()
    gate(base, var, noise)
    result = compare(base, var, noise)
    recall = result["metrics"][PRIMARY]
    assert recall["pairs"] == 18
    assert recall["mean_delta"] == 0.1
    assert recall["ci_low"] is not None
    assert recall["ci_low"] > 0
    assert (recall["better"], recall["worse"], recall["equal"]) == (17, 0, 1)
    assert result["noise"][PRIMARY] == {"noise": 0.0, "pairs": 3}
    assert result["verdict"] == "improvement"
    assert json.dumps(result, sort_keys=True) == json.dumps(
        compare(base, var, noise), sort_keys=True
    )


def test_no_change_is_no_demonstrated_improvement() -> None:
    base, var, noise = baseline_record(), variant_record(rows(0.6)), noise_record()
    result = compare(base, var, noise)
    assert result["verdict"] == "no_demonstrated_improvement"
    assert result["metrics"][PRIMARY]["equal"] == 18


def test_the_probe_noise_is_the_mean_absolute_difference() -> None:
    probe = per_metric()
    for question_id, shift in zip(DEV[:3], (0.3, -0.3, 0.0), strict=True):
        probe[question_id][PRIMARY] = round(0.6 + shift, 6)
    result = compare(baseline_record(), variant_record(rows(rising(RISE))), noise_record(probe))
    assert result["noise"][PRIMARY] == {"noise": 0.2, "pairs": 3}
    assert result["verdict"] == "no_demonstrated_improvement"  # +0.1 is below the noise 0.2


def test_nan_in_one_arm_loses_the_pair_and_names_arm_and_cause() -> None:
    values = rising(RISE)
    for question_id in ELIGIBLE[:2]:
        values[question_id][PRIMARY] = None
    var = variant_record(rows(values, causes={(ELIGIBLE[0], PRIMARY): "judge_schema"}))
    result = compare(baseline_record(), var, noise_record())
    recall = result["metrics"][PRIMARY]
    assert recall["pairs"] == 16
    assert recall["lost"] == {"variant:judge_schema": 1, "variant:judge_timeout": 1}
    assert result["metrics"]["faithfulness"]["pairs"] == 18


def test_an_exclusion_in_one_arm_is_counted_and_too_few_pairs_are_inconclusive() -> None:
    excluded = 18 - MIN_PAIRS + 1  # one pair fewer than the minimum
    exclusions = dict.fromkeys(ELIGIBLE[:excluded], "generation_error")
    var = variant_record(rows(rising(RISE), exclusions=exclusions))
    result = compare(baseline_record(), var, noise_record())
    assert result["metrics"][PRIMARY]["pairs"] == MIN_PAIRS - 1
    assert result["metrics"][PRIMARY]["lost"] == {"variant:generation_error": excluded}
    assert result["verdict"] == "inconclusive"
    assert result["populations"]["transitions"] == {"clean -> generation_error": excluded}


@pytest.mark.parametrize(("excluded", "verdict"), [(3, "improvement"), (4, "inconclusive")])
def test_fifteen_valid_pairs_are_the_minimum(excluded: int, verdict: str) -> None:
    """The protocol's minimum, in literal numbers: 15 of 18 pairs decide, 14 do not."""
    exclusions = dict.fromkeys(ELIGIBLE[-excluded:], "generation_error")
    var = variant_record(rows(rising(RISE), exclusions=exclusions))
    result = compare(baseline_record(), var, noise_record())
    assert result["metrics"][PRIMARY]["pairs"] == 18 - excluded
    assert result["verdict"] == verdict


def test_a_probe_without_valid_pairs_is_inconclusive() -> None:
    probe = per_metric(**{PRIMARY: None})
    result = compare(baseline_record(), variant_record(rows(rising(RISE))), noise_record(probe))
    assert result["noise"][PRIMARY] == {"noise": None, "pairs": 0}
    assert result["verdict"] == "inconclusive"


def test_a_metric_with_many_nan_is_flagged_unreliable() -> None:
    values = per_metric()
    for question_id in ELIGIBLE[:4]:
        values[question_id]["answer_relevancy"] = None
    result = compare(baseline_record(), variant_record(rows(values)), noise_record())
    assert result["metrics"]["answer_relevancy"]["variant"]["unreliable"] is True
    assert result["metrics"]["faithfulness"]["variant"]["unreliable"] is False


def test_the_ceiling_is_flagged() -> None:
    assert compare(baseline_record(0.95), variant_record(rows(0.95)), noise_record(0.95))["ceiling"]
    assert not compare(baseline_record(), variant_record(rows(0.6)), noise_record())["ceiling"]


def test_sensitivity_uses_the_pairs_answered_in_both_arms() -> None:
    var = variant_record(rows(rising(RISE), abstained=frozenset(ELIGIBLE[:3])))
    result = compare(baseline_record(), var, noise_record())
    assert result["sensitivity_answered_both"]["questions"] == 15
    assert result["sensitivity_answered_both"][PRIMARY]["pairs"] == 15


# --- the gate ---------------------------------------------------------------------------------


def good() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    return baseline_record(), variant_record(rows(0.6)), noise_record()


@pytest.mark.parametrize("field", [*SHARED, "judge"])
def test_every_shared_part_is_checked(field: str) -> None:
    base, var, noise = good()
    var["provenance"][field] = {"changed": True} if field == "judge" else "changed"
    with pytest.raises(NotComparable, match=f"differs: .*{field}"):
        gate(base, var, noise)


@pytest.mark.parametrize(
    ("role", "field", "value", "part"),
    [
        ("baseline", "protocol_sha256", "0" * 64, "protocol_sha256"),
        ("variant", "started_utc", "2026-12-01T00:00:00+00:00", "started_utc"),
        ("baseline", "effective_settings_sha256", VARIANT_SETTINGS, "effective_settings_sha256"),
        ("variant", "effective_settings_sha256", BASELINE_SETTINGS, "effective_settings_sha256"),
        ("variant", "perturbation", "reverse_contexts", "perturbation"),
        ("variant", "variant", "other-variant", "variant"),
    ],
)
def test_each_arm_rule_is_checked(role: str, field: str, value: str, part: str) -> None:
    base, var, noise = good()
    (base if role == "baseline" else var)["provenance"][field] = value
    with pytest.raises(NotComparable, match=f"differs: {part}"):
        gate(base, var, noise)


def test_a_partial_record_is_refused() -> None:
    base, var, noise = good()
    var["partial"] = True
    with pytest.raises(NotComparable, match="differs: partial"):
        gate(base, var, noise)


def test_both_arms_under_one_old_protocol_are_refused() -> None:
    """Equal to each other is not enough: each arm must carry the code's protocol."""
    base, var, noise = good()
    for record in (base, var, noise):
        record["provenance"]["protocol_sha256"] = "0" * 64
    with pytest.raises(NotComparable, match=r"another protocol \(differs: protocol_sha256\)"):
        gate(base, var, noise)


def test_records_over_other_questions_are_refused_without_naming_them() -> None:
    base, var, noise = good()
    var["samples"] = list(reversed(var["samples"]))
    with pytest.raises(NotComparable, match="differs: samples") as caught:
        gate(base, var, noise)
    assert not any(h in str(caught.value) for h in HOLDOUT)


@pytest.mark.parametrize(
    ("field", "value", "part"),
    [
        ("captures_sha256", "2" * 64, "captures_sha256"),
        # wrong under either probe method: another seed than the protocol's, another window
        ("judge", {"model": "qwen2.5-coder-7b-rag", "seed": 99, "num_ctx": 16384}, "judge"),
        ("judge", {"model": "qwen2.5-coder-7b-rag", "seed": PROBE_SEED, "num_ctx": 8192}, "judge"),
        ("perturbation", "none", "perturbation"),
        ("probe", False, "perturbation"),
        ("started_utc", "2026-12-01T00:00:00+00:00", "started_utc"),
        ("harness_sha256", "f" * 64, "harness_sha256"),
    ],
)
def test_the_probe_must_be_the_protocols(field: str, value: object, part: str) -> None:
    base, var, noise = good()
    noise["provenance"][field] = value
    with pytest.raises(NotComparable, match=f"differs: .*{part}"):
        gate(base, var, noise)


def test_the_probe_must_judge_the_protocols_questions() -> None:
    base, var, _ = good()
    noise = noise_record()
    noise["samples"] = noise["samples"][:2]
    with pytest.raises(NotComparable, match="differs: samples"):
        gate(base, var, noise)


# --- what may be printed ----------------------------------------------------------------------


def test_output_never_shows_the_holdout_per_id() -> None:
    result = compare(baseline_record(), variant_record(rows(rising(RISE))), noise_record())
    text = "\n".join(output_lines(result))
    assert not any(h in text for h in HOLDOUT)
    assert all(d in text for d in DEV)
    assert text.splitlines()[-1].startswith("VERDICT: improvement")
    assert all(m in text for m in METRICS)

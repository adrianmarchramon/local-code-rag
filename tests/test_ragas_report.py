"""Phase 7, Step 7 (B4): ``ragas-report``: deterministic Markdown, no holdout per ID.

Hermetic: synthetic numeric records. The headline comes from the verdict alone ("improved"
only for ``improvement``); a partial record is announced at the top and never as complete; a
metric that is NaN everywhere shows no mean (never 0); the holdout never appears per ID.
"""

from __future__ import annotations

from typing import Any

import pytest
from ragas_records import (
    DEV,
    ELIGIBLE,
    HOLDOUT,
    baseline_record,
    noise_record,
    per_metric,
    rows,
    variant_record,
)

from src.evaluation.ragas_compare import compare
from src.evaluation.ragas_protocol import PRIMARY, Verdict
from src.evaluation.ragas_record import build_record
from src.evaluation.ragas_report import HEADLINES, render


def comparison_for(
    verdict: Verdict,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    base, noise = baseline_record(), noise_record()
    values = per_metric()
    if verdict is Verdict.IMPROVEMENT:
        for i, question_id in enumerate(ELIGIBLE):
            values[question_id][PRIMARY] = 0.7 + (0.05 if i % 2 else 0.0)
    elif verdict is Verdict.REGRESSION:
        for question_id in ELIGIBLE:
            values[question_id]["faithfulness"] = 0.3
    elif verdict is Verdict.INCONCLUSIVE:
        for question_id in ELIGIBLE[:5]:
            values[question_id][PRIMARY] = None
    var = variant_record(rows(values))
    result = compare(base, var, noise)
    assert result["verdict"] == verdict.value
    return base, var, noise, result


@pytest.mark.parametrize("verdict", list(Verdict))
def test_one_headline_per_verdict_and_improved_only_for_improvement(verdict: Verdict) -> None:
    base, var, noise, result = comparison_for(verdict)
    text = render(base, variant=var, noise=noise, comparison=result)
    headline = next(
        line for line in text.splitlines() if line.startswith("**") and line.endswith("**")
    )
    assert ("improved" in headline) is (verdict is Verdict.IMPROVEMENT)
    assert headline.strip("*").startswith(HEADLINES[verdict.value].split("{")[0])
    assert f"Verdict `{verdict.value}`" in text


def test_the_report_is_deterministic_byte_for_byte() -> None:
    base, var, noise, result = comparison_for(Verdict.IMPROVEMENT)
    again = compare(base, var, noise)
    assert render(base, variant=var, noise=noise, comparison=result) == render(
        base, variant=var, noise=noise, comparison=again
    )


def test_the_holdout_never_appears_per_id() -> None:
    base, var, noise, result = comparison_for(Verdict.IMPROVEMENT)
    for text in (render(base), render(base, variant=var, noise=noise, comparison=result)):
        assert not any(h in text for h in HOLDOUT)
        assert all(d in text for d in DEV)


def test_a_baseline_only_report_works() -> None:
    text = render(baseline_record())
    assert "Baseline only: no variant was compared." in text
    assert "## Limits" in text


def test_a_partial_record_is_announced_first_and_never_as_complete() -> None:
    partial = build_record(provenance=baseline_record()["provenance"], rows=rows(0.6, ids=DEV[:3]),
                           eligible_ids=ELIGIBLE)  # fmt: skip
    text = render(partial)
    status = text.splitlines()[2]
    assert status.startswith("**Baseline: PARTIAL**")
    assert "complete (" not in text


def test_a_metric_nan_everywhere_shows_no_mean() -> None:
    record = baseline_record()
    all_nan = build_record(
        provenance=record["provenance"],
        rows=rows(per_metric(answer_relevancy=None)),
        eligible_ids=ELIGIBLE,
    )
    line = next(
        row for row in render(all_nan).splitlines() if row.startswith("| answer_relevancy |")
    )
    assert "— (0/18)" in line
    assert "0.000" not in line

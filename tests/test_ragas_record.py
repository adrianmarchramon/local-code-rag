"""Phase 7, B4: populations, NaN causes, aggregates, the numeric record and the output filter."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

from src.evaluation.ragas_capture import Capture
from src.evaluation.ragas_metrics import (
    SMALL_N,
    SampleRow,
    aggregate,
    aggregates,
    population,
    row_for,
)
from src.evaluation.ragas_record import (
    RecordExists,
    build_record,
    output_lines,
    render_record,
    write_new,
)
from src.evaluation.ragas_scoring import METRIC_HALF, METRICS, MetricOutcome

SENTINEL = "SENTINEL_record_8a4"


def _capture(
    qid: str,
    *,
    split: str = "dev",
    lang: str = "en",
    status: str = "answered",
    complete: bool = True,
    warnings: tuple[str, ...] = (),
    exclusion: str | None = None,
) -> Capture:
    return Capture(
        id=qid, split=split, lang=lang, kind="explain", status=status, error=None,
        complete=complete, warnings=warnings, snippets=5, omitted=0, exclusion=exclusion,
        seconds=1.0, prompt_eval_count=10, eval_count=5, attempts=1,
        response=f"{SENTINEL} answer", contexts=(f"{SENTINEL} context",),
    )  # fmt: skip


def _ok(value: float) -> MetricOutcome:
    return MetricOutcome(value, None, 1, 0.5)


def _nan(cause: str) -> MetricOutcome:
    return MetricOutcome(None, cause, 1, 0.5)


def _all(outcome: MetricOutcome) -> dict[str, MetricOutcome]:
    return dict.fromkeys(METRICS, outcome)


def test_every_sample_is_in_exactly_one_population_by_precedence() -> None:
    assert (
        population(_capture("a", status="abstained", complete=False, warnings=("cut",)))
        == "abstained"
    )
    assert population(_capture("b", complete=False, warnings=("cut",))) == "cut"
    assert population(_capture("c", warnings=("no_citations",))) == "with_warnings"
    assert population(_capture("d")) == "clean"
    row = row_for(_capture("e", status="abstained", warnings=("x",)), {})
    assert (row.abstained, row.warnings) == (True, ("x",))  # the original flags are kept


def test_means_use_valid_values_only_and_never_hide_a_nan() -> None:
    rows = [
        row_for(_capture("a"), _all(_ok(1.0))),
        row_for(_capture("b"), _all(_ok(0.5))),
        row_for(_capture("c"), _all(_nan("judge_timeout"))),
        row_for(_capture("d", exclusion="footer_mismatch"), {}),
    ]

    agg: Any = aggregate(rows)
    faith = agg["metrics"]["faithfulness"]

    assert (faith["n"], faith["n_valid"], faith["mean"]) == (3, 2, 0.75)
    assert faith["nan_by_cause"] == {"judge_timeout": 1}
    assert (agg["samples"], agg["judged"], agg["excluded"]) == (4, 3, {"footer_mismatch": 1})


def test_all_nan_gives_a_null_mean_never_zero() -> None:
    agg: Any = aggregate([row_for(_capture("a"), _all(_nan("metric_undefined")))])

    assert agg["metrics"]["context_recall"]["mean"] is None
    assert agg["metrics"]["context_recall"]["n_valid"] == 0


def test_groups_and_the_small_n_warning() -> None:
    rows = [
        row_for(_capture("a", lang="es"), _all(_ok(1.0))),
        row_for(_capture("b", split="holdout"), _all(_ok(0.0))),
        row_for(_capture("c", status="abstained"), _all(_ok(0.0))),
    ]

    groups: Any = aggregates(rows)

    assert groups["overall"]["small_n"] is (SMALL_N > 3)
    assert set(groups["by_split"]) == {"dev", "holdout"}
    assert set(groups["by_lang"]) == {"en", "es"}
    assert set(groups["by_population"]) == {"abstained", "clean"}
    assert METRIC_HALF["context_recall"] == "retrieval"
    assert METRIC_HALF["faithfulness"] == "generation"


def _record(
    rows: list[SampleRow] | None = None, eligible: list[str] | None = None
) -> dict[str, object]:
    chosen: list[SampleRow] = rows if rows is not None else [
        row_for(_capture("d1"), _all(_ok(0.9))),
        row_for(_capture("h1", split="holdout"), _all(_ok(0.1))),
    ]  # fmt: skip
    return build_record(
        provenance={"corpus_head": "5c288080", "judge_digest": "e8af2b09"},
        rows=chosen,
        eligible_ids=eligible or ["d1", "h1"],
    )


def test_the_record_is_canonical_deterministic_and_content_free() -> None:
    first, second = render_record(_record()), render_record(_record())

    assert first == second
    assert SENTINEL not in first
    parsed = json.loads(first)
    assert parsed["partial"] is False
    assert parsed["missing_ids"] == []
    assert list(parsed) == sorted(parsed)


def test_a_record_that_misses_eligible_questions_is_partial() -> None:
    record = _record(eligible=["d1", "h1", "d2"])

    assert record["partial"] is True
    assert record["missing_ids"] == ["d2"]


def test_a_literal_nan_can_never_be_written() -> None:
    broken = row_for(_capture("d1"), _all(MetricOutcome(math.nan, None, 1, 0.5)))

    with pytest.raises(ValueError, match="JSON compliant"):
        render_record(_record([broken]))


def test_records_are_never_overwritten(tmp_path: Path) -> None:
    path = tmp_path / "ragas_baseline.json"
    write_new(path, _record())
    before = path.read_bytes()

    with pytest.raises(RecordExists, match="never overwritten"):
        write_new(path, _record(eligible=["d1"]))

    assert path.read_bytes() == before
    assert oct(path.stat().st_mode & 0o777) == "0o644"
    write_new(path, _record(eligible=["d1", "h1", "x"]), overwrite=True)  # only with the owner's OK
    assert json.loads(path.read_text())["partial"] is True


def test_the_output_shows_dev_per_id_and_the_holdout_only_aggregated() -> None:
    record = _record([
        row_for(_capture("dev-01"), _all(_ok(0.9))),
        row_for(_capture("hold-01", split="holdout"), _all(_nan("judge_schema"))),
        row_for(_capture("hold-02", split="holdout", exclusion="context_mismatch"), {}),
    ], eligible=["dev-01", "hold-01", "hold-02"])  # fmt: skip

    text = "\n".join(output_lines(record))

    assert "dev dev-01 [clean]: faithfulness 0.900" in text
    assert "hold-01" not in text
    assert "hold-02" not in text
    assert "split holdout n=2 judged=1" in text
    assert "excluded before RAGAS: {'context_mismatch': 1}" in text
    assert SENTINEL not in text

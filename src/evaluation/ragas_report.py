"""Phase 7, Step 7 (B4): the evaluation report, Markdown, deterministic byte for byte (pure).

Built from the numeric records and, when there is one, the comparison of
:mod:`src.evaluation.ragas_compare` (the verdict is computed there only: this module never
re-decides it). No clock: every date comes from the records. No content: numbers, IDs of the
dev split, hashes and fixed text. The holdout is reported aggregated, never per ID.

The headline sentence comes from the verdict alone (:data:`HEADLINES`); it says "improved"
only for ``improvement``. A partial record is announced at the top. The limits are fixed
text: a 7B local judge that grades its own model's answers, without human calibration; n = 18
with a spent holdout; a correct abstention scores about 0; recall depends on the owner's
references; context precision over a different k; the variant is never adopted.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Final

from src.evaluation.ragas_protocol import (
    CEILING,
    GUARDRAIL,
    MIN_EFFECT,
    MIN_PAIRS,
    PRIMARY,
    protocol_sha256,
)
from src.evaluation.ragas_scoring import METRIC_HALF, METRICS

HEADLINES: Final = {
    "improvement": (
        "The variant `{variant}` improved {primary} by {delta} (95% CI [{low}, {high}], "
        "{pairs} pairs) without lowering {guardrail} beyond its threshold. It is not adopted: "
        "adopting it is a separate decision that would void the verified Phase 5 result."
    ),
    "no_demonstrated_improvement": (
        "No improvement was demonstrated: the variant `{variant}` changed {primary} by {delta} "
        "(95% CI [{low}, {high}], {pairs} pairs), which does not meet the pre-registered rule. "
        "This is not evidence that the two configurations are equal."
    ),
    "regression": "The variant `{variant}` regressed by the pre-registered rule: {reason}.",
    "inconclusive": "The comparison is inconclusive by the pre-registered rule: {reason}.",
}
POINTS_TO: Final = {
    "context_precision": "the useful snippets are not ranked first (retrieval ranking)",
    "context_recall": "what the reference needs did not reach the prompt (retrieval, budget)",
    "faithfulness": "the answer states things the snippets do not support (grounding)",
    "answer_relevancy": "the answer drifts from the question, or abstains",
}
LIMITS: Final = (
    "The judge is the same local 7B model that generates the answers (self-evaluation), "
    "uncalibrated against a human verdict: its numbers compare two arms measured the same way; "
    "they are not an absolute grade.",
    "n = 18 questions (12 dev, 6 holdout); the holdout was spent by the Phase 5 key test, so "
    "nothing here is a fresh held-out confirmation. Every subgroup is descriptive.",
    "A correct abstention scores about 0 on answer relevancy and leaves faithfulness undefined: "
    "populations are reported apart.",
    "Context recall depends on the owner's references (3-5 sentences each, written blind).",
    "Context precision is computed over the snippets each arm put in the prompt (5 against up "
    "to 8): a lower value with more snippets is not a worse retrieval by itself.",
    "The variant is measured, never adopted (F7-P1); the frozen configuration is unchanged.",
    "Values are rounded to 3 decimals here; the records keep 6.",
)


def _f(value: object, signed: bool = False) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:+.3f}" if signed else f"{value:.3f}"
    return str(value)


def _nan(causes: Mapping[str, int]) -> str:
    return ", ".join(f"{k} {v}" for k, v in sorted(causes.items())) or "none"


def headline(comparison: Mapping[str, Any] | None, variant: str) -> str:
    if comparison is None:
        return "Baseline only: no variant was compared."
    m = comparison["metrics"][PRIMARY]
    return HEADLINES[comparison["verdict"]].format(
        variant=variant,
        primary=PRIMARY,
        guardrail=GUARDRAIL,
        delta=_f(m["mean_delta"], signed=True),
        low=_f(m["ci_low"], signed=True),
        high=_f(m["ci_high"], signed=True),
        pairs=m["pairs"],
        reason=comparison["reason"],
    )


def _status(record: Mapping[str, Any], role: str) -> str:
    if record["partial"]:
        return (
            f"**{role}: PARTIAL** — {len(record['missing_ids'])} of {record['eligible']} "
            "eligible questions missing; these numbers are not the complete evaluation."
        )
    return f"{role}: complete ({record['eligible']} eligible questions)."


def _metrics_table(baseline: Mapping[str, Any], variant: Mapping[str, Any] | None) -> list[str]:
    head = (
        "| Metric | Half | A low value points to (hypothesis) | Baseline (valid/n) | NaN by cause |"
    )
    rule = "|---|---|---|---|---|"
    if variant is not None:
        head += " Variant (valid/n) | NaN by cause |"
        rule += "---|---|"
    lines = [head, rule]
    for half in ("retrieval", "generation"):
        for metric in (m for m in METRICS if METRIC_HALF[m] == half):
            b = baseline["aggregates"]["overall"]["metrics"][metric]
            row = (
                f"| {metric} | {half} | {POINTS_TO[metric]} | {_f(b['mean'])} "
                f"({b['n_valid']}/{b['n']}) | {_nan(b['nan_by_cause'])} |"
            )
            if variant is not None:
                v = variant["aggregates"]["overall"]["metrics"][metric]
                row += f" {_f(v['mean'])} ({v['n_valid']}/{v['n']}) | {_nan(v['nan_by_cause'])} |"
            lines.append(row)
    return lines


def _groups(record: Mapping[str, Any]) -> list[str]:
    lines = [
        "| Group | Questions | " + " | ".join(METRICS) + " |",
        "|---|---|" + "---|" * len(METRICS),
    ]
    agg = record["aggregates"]
    for section in ("by_population", "by_lang", "by_kind", "by_split"):
        for value, group in agg[section].items():
            small = " (small n)" if group.get("small_n") else ""
            cells = [
                f"{_f(group['metrics'][m]['mean'])} ({group['metrics'][m]['n_valid']}/"
                f"{group['metrics'][m]['n']})"
                for m in METRICS
            ]
            lines.append(
                f"| {section[3:]}: {value}{small} | {group['samples']} | "
                + " | ".join(cells)
                + " |"
            )
    return lines


def _comparison(comparison: Mapping[str, Any]) -> list[str]:
    lines = [
        "| Metric | Role | Pairs | Mean Δ | Median Δ | 95% CI | Better/worse/equal | Lost pairs |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for metric in METRICS:
        m = comparison["metrics"][metric]
        lost = ", ".join(f"{k} {v}" for k, v in m["lost"].items()) or "none"
        unreliable = (
            " (unreliable: NaN share)"
            if m["baseline"]["unreliable"] or m["variant"]["unreliable"]
            else ""
        )
        lines.append(
            f"| {metric}{unreliable} | {m['role']} | {m['pairs']} | {_f(m['mean_delta'], True)} | "
            f"{_f(m['median_delta'], True)} | "
            f"[{_f(m['ci_low'], True)}, {_f(m['ci_high'], True)}] | "
            f"{m['better']}/{m['worse']}/{m['equal']} | {lost} |"
        )
    lines.append("")
    for metric, n in comparison["noise"].items():
        threshold = None if n["noise"] is None else max(MIN_EFFECT, n["noise"])
        lines.append(
            f"- Probe noise of {metric}: {_f(n['noise'])} over {n['pairs']} pairs; threshold "
            f"max({MIN_EFFECT}, noise) = {_f(threshold)}."
        )
    s = comparison["sensitivity_answered_both"]
    lines.append(
        f"- Sensitivity, the {s['questions']} questions answered in both arms (descriptive): "
        + "; ".join(
            f"{m} mean Δ {_f(s[m]['mean_delta'], True)} over {s[m]['pairs']} pairs, 95% CI "
            f"[{_f(s[m]['ci_low'], True)}, {_f(s[m]['ci_high'], True)}]"
            for m in (PRIMARY, GUARDRAIL)
        )
        + "."
    )
    p = comparison["populations"]
    transitions = ", ".join(f"{k}: {v}" for k, v in p["transitions"].items()) or "none"
    lines.append(
        f"- Populations: baseline {p['baseline']}; variant {p['variant']}; "
        f"transitions {transitions}."
    )
    if comparison["ceiling"]:
        lines.append(
            f"- Ceiling: the baseline's {PRIMARY} is at least {CEILING}; "
            "there is little room to rise."
        )
    for section in ("by_split", "by_lang", "by_kind"):
        for group, body in comparison[section].items():
            small = ", small n" if body["small_n"] else ""
            lines.append(
                f"- {section[3:]} {group} ({body['questions']} questions{small}, descriptive): "
                + "; ".join(
                    f"{m} {_f(body[m]['mean_delta'], True)} ({body[m]['pairs']})" for m in METRICS
                )
                + "."
            )
    return lines


def _dev(record: Mapping[str, Any], comparison: Mapping[str, Any] | None) -> list[str]:
    head = "| ID | Population | " + " | ".join(METRICS) + " |"
    lines = [head, "|---|---|" + "---|" * len(METRICS)]
    for sample in record["samples"]:
        if sample["split"] != "dev":
            continue
        cells = []
        for metric in METRICS:
            outcome = sample["metrics"].get(metric)
            if sample["exclusion"] or outcome is None:
                cell = "—"
            elif outcome["value"] is None:
                cell = f"NaN ({outcome['cause']})"
            else:
                cell = _f(outcome["value"])
            if comparison is not None:
                delta = comparison["dev_deltas"].get(sample["id"], {}).get(metric)
                cell += f" / Δ {_f(delta, True)}"
            cells.append(cell)
        lines.append(
            f"| {sample['id']} | {sample['exclusion'] or sample['population']} | "
            + " | ".join(cells)
            + " |"
        )
    return lines


def _provenance(record: Mapping[str, Any], role: str) -> list[str]:
    p = record["provenance"]
    keys = (
        "variant", "started_utc", "ended_utc", "sessions", "corpus_head", "node_digest",
        "fingerprint_sha256", "effective_settings_sha256", "model_digest", "embedder_digest",
        "judge_digest", "ollama_version", "ragas_version", "golden_sha256", "references_sha256",
        "harness_sha256", "protocol_sha256", "captures_sha256", "perturbation",
    )  # fmt: skip
    cells = []
    for key in keys:
        value = p.get(key)
        text = str(value)[:12] if isinstance(value, str) and len(value) >= 40 else str(value)
        cells.append(f"{key} `{text}`")
    calls = p.get("judge_calls") or {}
    cells.append(
        "judge calls " + (", ".join(f"{k} {v}" for k, v in sorted(calls.items())) or "none")
    )
    return [f"- {role}: " + "; ".join(cells) + "."]


def render(
    baseline: Mapping[str, Any],
    *,
    variant: Mapping[str, Any] | None = None,
    noise: Mapping[str, Any] | None = None,
    comparison: Mapping[str, Any] | None = None,
) -> str:
    """The report (see the module docstring)."""
    variant_name = str((variant or baseline)["provenance"].get("variant"))
    lines = ["# RAGAS evaluation report (Phase 7)", ""]
    lines.append(_status(baseline, "Baseline"))
    if variant is not None:
        lines.append("")
        lines.append(_status(variant, f"Variant `{variant_name}`"))
    lines += ["", f"**{headline(comparison, variant_name)}**", ""]
    if comparison is not None:
        lines.append(
            f"Verdict `{comparison['verdict']}` by the protocol "
            f"`{comparison['protocol_sha256'][:12]}` "
            f"(primary {PRIMARY}, guardrail {GUARDRAIL}, at least {MIN_PAIRS} valid pairs; "
            "docs/decisions.md section 21)."
        )
        lines.append("")
    lines += ["## The four metrics", ""]
    lines += _metrics_table(baseline, variant)
    if comparison is not None:
        lines += ["", "## Baseline against variant (paired)", ""]
        lines += _comparison(comparison)
    lines += ["", "## Baseline by population, language, kind and split", ""]
    lines += _groups(baseline)
    excluded = baseline["aggregates"]["overall"]["excluded"]
    lines += ["", "## Excluded before RAGAS", ""]
    lines.append(f"- Baseline: {', '.join(f'{k} {v}' for k, v in excluded.items()) or 'none'}.")
    if variant is not None:
        excluded_v = variant["aggregates"]["overall"]["excluded"]
        lines.append(
            f"- Variant: {', '.join(f'{k} {v}' for k, v in excluded_v.items()) or 'none'}."
        )
    lines += ["", "## Dev questions (baseline value" + (" / variant Δ)" if comparison else ")"), ""]
    lines += _dev(baseline, comparison)
    lines += ["", "The holdout is reported aggregated only, never per question.", ""]
    lines += ["## Limits", ""]
    lines += [f"- {text}" for text in LIMITS]
    lines += ["", "## Provenance", ""]
    lines += _provenance(baseline, "Baseline")
    if variant is not None:
        lines += _provenance(variant, "Variant")
    if noise is not None:
        lines += _provenance(noise, "Probe")
    lines += [
        "",
        "## How to reproduce",
        "",
        "`make ragas-compare` and `make ragas-report` with the same records give the same "
        "comparison and this same file, byte for byte; the runs themselves are in "
        "docs/decisions.md section 21 (the owner's guide).",
        "",
        f"Protocol sha256 `{protocol_sha256()}`.",
        "",
    ]
    return "\n".join(lines)

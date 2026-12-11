"""Phase 7, Step 6 (B3): compare the baseline and the variant by the pre-registered protocol.

Read-only and offline: three numeric records (baseline, variant, noise probe) and the variant
file; no index, no Ollama, no ``ragas``. Everything here is pure but :func:`load_record`.

1. **Comparability, fail closed** (:class:`NotComparable`, exit 13, naming the part, never a
   value or an ID): format and version; complete records; equal corpus HEAD, node digest,
   fingerprint, golden, references, judge (configuration and digest), RAGAS version, model,
   embedder, Ollama version, harness and protocol; the protocol is this code's; every run
   started after the protocol was fixed; the baseline has the frozen effective settings and
   the variant those of the variant file. The probe judged the baseline's own captures, on the
   probe's questions, under the probe's method; only what the method changes may differ.
2. **Pairs**: per metric, the eligible questions valid in both arms; every lost pair is
   counted by arm and cause (an exclusion before RAGAS or the NaN cause). Nothing is imputed.
3. **Statistics** (:mod:`src.evaluation.ragas_stats`): mean and median paired difference, the
   bootstrap interval, better/worse/equal; arm means with ``n_valid`` and ``n``; populations
   per arm and their transitions; split, language and kind breakdowns (descriptive, small-n
   flagged); the sensitivity analysis on the pairs answered in both arms (descriptive).
4. **Verdict**: :func:`src.evaluation.ragas_protocol.decide`, nothing else.

:func:`output_lines` is what may be printed: aggregates, and per-ID differences for the dev
split only; the holdout never per ID, not even in an error.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

from src.evaluation.generation import InputMismatch, UsageProblem
from src.evaluation.ragas_protocol import (
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    CEILING,
    CI_LEVEL,
    DESCRIPTIVE,
    GUARDRAIL,
    MIN_PAIRS,
    NAN_UNRELIABLE_SHARE,
    PRIMARY,
    PROBE_METHOD,
    PROBE_METRICS,
    PROBE_SEED,
    PROTOCOL_FIXED_UTC,
    Evidence,
    decide,
    probe_ids,
    protocol_sha256,
)
from src.evaluation.ragas_record import RECORD_FORMAT, RECORD_VERSION
from src.evaluation.ragas_scoring import METRICS
from src.evaluation.ragas_stats import PairedSummary, mean, summarize

SHARED: Final = (
    "corpus_head",
    "node_digest",
    "fingerprint_sha256",
    "retrieval_baseline_sha256",
    "golden_sha256",
    "references_sha256",
    "judge_digest",
    "ragas_version",
    "model_digest",
    "embedder_digest",
    "ollama_version",
    "harness_sha256",
    "protocol_sha256",
    "protocol_version",
)
COMPARISON_FORMAT: Final = "local-code-rag/ragas-comparison"
COMPARISON_VERSION: Final = 1


class NotComparable(InputMismatch):
    """Two records may not be compared; the message names the part (exit 13)."""


def load_record(path: Path) -> dict[str, Any]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except OSError as error:
        raise UsageProblem(f"cannot read {path.name} ({type(error).__name__})") from None
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise NotComparable(f"{path.name} is not a JSON record (differs: format)") from None
    if not isinstance(raw, dict):
        raise NotComparable(f"{path.name} is not a JSON record (differs: format)")
    if raw.get("format") != RECORD_FORMAT or raw.get("version") != RECORD_VERSION:
        raise NotComparable(
            f"{path.name} is not a {RECORD_FORMAT} v{RECORD_VERSION} record (differs: format)"
        )
    return raw


def _prov(record: Mapping[str, Any]) -> Mapping[str, Any]:
    value = record.get("provenance")
    if not isinstance(value, dict):
        raise NotComparable("a record has no provenance (differs: provenance)")
    return value


def _differing(a: Mapping[str, Any], b: Mapping[str, Any], keys: Sequence[str]) -> list[str]:
    return [
        k
        for k in keys
        if json.dumps(a.get(k), sort_keys=True) != json.dumps(b.get(k), sort_keys=True)
    ]


def check_arm(record: Mapping[str, Any], role: str, expected_settings_sha256: str) -> None:
    prov = _prov(record)
    if record.get("partial"):
        raise NotComparable(f"the {role} record is partial (differs: partial)")
    if prov.get("protocol_sha256") != protocol_sha256():
        raise NotComparable(
            f"the {role} record was made under another protocol (differs: protocol_sha256)"
        )
    if not str(prov.get("started_utc", "")) > PROTOCOL_FIXED_UTC.replace("Z", "+00:00"):
        raise NotComparable(
            f"the {role} run started before the protocol was fixed (differs: started_utc)"
        )
    if prov.get("perturbation") != "none" or prov.get("probe"):
        raise NotComparable(f"the {role} record is a probe (differs: perturbation)")
    if prov.get("effective_settings_sha256") != expected_settings_sha256:
        raise NotComparable(
            f"the {role} record's settings are not the expected ones "
            "(differs: effective_settings_sha256)"
        )


def check_comparable(
    baseline: Mapping[str, Any],
    variant: Mapping[str, Any],
    noise: Mapping[str, Any],
    *,
    baseline_settings_sha256: str,
    variant_settings_sha256: str,
    variant_name: str,
) -> None:
    """Every rule of point 1 of the module docstring; raises :class:`NotComparable`."""
    check_arm(baseline, "baseline", baseline_settings_sha256)
    check_arm(variant, "variant", variant_settings_sha256)
    pb, pv, pn = _prov(baseline), _prov(variant), _prov(noise)
    if pb.get("variant") != "baseline" or pv.get("variant") != variant_name:
        raise NotComparable(
            "the records are not the baseline and the declared variant (differs: variant)"
        )
    parts = _differing(pb, pv, [*SHARED, "judge"])
    if parts:
        raise NotComparable(f"baseline and variant differ (differs: {', '.join(parts)})")
    if [s["id"] for s in baseline["samples"]] != [s["id"] for s in variant["samples"]]:
        raise NotComparable("baseline and variant cover different questions (differs: samples)")
    # the probe
    if not pn.get("probe") or pn.get("perturbation") != PROBE_METHOD:
        raise NotComparable("the noise record is not the protocol's probe (differs: perturbation)")
    parts = _differing(pb, pn, [*SHARED, "captures_sha256", "variant", "effective_settings_sha256"])
    judge_b, judge_n = dict(pb.get("judge") or {}), dict(pn.get("judge") or {})
    if PROBE_METHOD == "seed":
        if judge_n.get("seed") != PROBE_SEED:
            parts.append("judge")
        judge_n["seed"] = judge_b.get("seed")
    if (
        json.dumps(judge_b, sort_keys=True) != json.dumps(judge_n, sort_keys=True)
        and "judge" not in parts
    ):
        parts.append("judge")
    if parts:
        raise NotComparable(
            f"the probe and the baseline differ (differs: {', '.join(sorted(parts))})"
        )
    if not str(pn.get("started_utc", "")) > PROTOCOL_FIXED_UTC.replace("Z", "+00:00"):
        raise NotComparable(
            "the probe started before the protocol was fixed (differs: started_utc)"
        )
    expected = probe_ids([(s["id"], s["split"]) for s in baseline["samples"]])
    if [s["id"] for s in noise["samples"]] != expected:
        raise NotComparable("the probe did not judge the protocol's questions (differs: samples)")


def _value(sample: Mapping[str, Any], metric: str) -> tuple[float | None, str]:
    """The value of a metric, or None and why (the exclusion or the NaN cause)."""
    if sample.get("exclusion"):
        return None, str(sample["exclusion"])
    outcome = sample["metrics"].get(metric)
    if outcome is None:
        return None, "not_judged"
    if outcome["value"] is None:
        return None, str(outcome["cause"])
    return float(outcome["value"]), ""


def paired(
    baseline: Sequence[Mapping[str, Any]], variant: Sequence[Mapping[str, Any]], metric: str
) -> tuple[dict[str, float], dict[str, int]]:
    """Per-ID deltas of the pairs valid in both arms, and the lost pairs by ``arm:cause``."""
    by_id = {s["id"]: s for s in variant}
    deltas: dict[str, float] = {}
    lost: Counter[str] = Counter()
    for sample in baseline:
        b, why_b = _value(sample, metric)
        v, why_v = _value(by_id[sample["id"]], metric)
        if b is not None and v is not None:
            deltas[sample["id"]] = v - b
            continue
        if b is None:
            lost[f"baseline:{why_b}"] += 1
        if v is None:
            lost[f"variant:{why_v}"] += 1
    return deltas, dict(sorted(lost.items()))


def _summary(deltas: Sequence[float]) -> PairedSummary:
    return summarize(deltas, resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED, level=CI_LEVEL)


def noise_of(
    baseline: Sequence[Mapping[str, Any]], probe: Sequence[Mapping[str, Any]], metric: str
) -> tuple[float | None, int]:
    """The probe's noise of a metric: mean absolute difference over its valid pairs."""
    by_id = {s["id"]: s for s in baseline}
    diffs = []
    for sample in probe:
        p, _ = _value(sample, metric)
        b, _ = _value(by_id[sample["id"]], metric)
        if p is not None and b is not None:
            diffs.append(abs(p - b))
    return mean(diffs), len(diffs)


def _arm(record: Mapping[str, Any], metric: str) -> dict[str, Any]:
    m = record["aggregates"]["overall"]["metrics"][metric]
    eligible = int(record["eligible"])
    share = round((eligible - int(m["n_valid"])) / eligible, 6) if eligible else 1.0
    return {
        "mean": m["mean"],
        "n_valid": m["n_valid"],
        "n": m["n"],
        "eligible": eligible,
        "nan_by_cause": m["nan_by_cause"],
        "unreliable": share > NAN_UNRELIABLE_SHARE,
    }


def _breakdown(
    baseline: Sequence[Mapping[str, Any]],
    deltas_by_metric: Mapping[str, Mapping[str, float]],
    key: str,
) -> dict[str, Any]:
    groups = sorted({str(s[key]) for s in baseline})
    out: dict[str, Any] = {}
    for group in groups:
        ids = {s["id"] for s in baseline if str(s[key]) == group}
        out[group] = {"questions": len(ids), "small_n": len(ids) < 10}
        for metric in METRICS:
            values = [d for i, d in deltas_by_metric[metric].items() if i in ids]
            out[group][metric] = {"pairs": len(values), "mean_delta": mean(values)}
    return out


def compare(
    baseline: Mapping[str, Any], variant: Mapping[str, Any], noise: Mapping[str, Any]
) -> dict[str, Any]:
    """The comparison (point 2-4 of the module docstring); the records are already checked."""
    b_samples, v_samples = baseline["samples"], variant["samples"]
    metrics: dict[str, Any] = {}
    deltas_by_metric: dict[str, dict[str, float]] = {}
    for metric in METRICS:
        deltas, lost = paired(b_samples, v_samples, metric)
        deltas_by_metric[metric] = deltas
        metrics[metric] = {
            "role": "primary"
            if metric == PRIMARY
            else "guardrail"
            if metric == GUARDRAIL
            else "descriptive",
            **_summary(list(deltas.values())).to_dict(),
            "lost": lost,
            "baseline": _arm(baseline, metric),
            "variant": _arm(variant, metric),
        }
    noise_values = {}
    for metric in PROBE_METRICS:
        value, pairs = noise_of(b_samples, noise["samples"], metric)
        noise_values[metric] = {"noise": value, "pairs": pairs}
    evidence = {
        name: Evidence(
            pairs=metrics[name]["pairs"],
            mean_delta=metrics[name]["mean_delta"],
            ci_low=metrics[name]["ci_low"],
            ci_high=metrics[name]["ci_high"],
            noise=noise_values[name]["noise"],
        )
        for name in (PRIMARY, GUARDRAIL)
    }
    verdict, reason = decide(evidence[PRIMARY], evidence[GUARDRAIL])
    answered = {
        s["id"]
        for s, v in zip(b_samples, v_samples, strict=True)
        if not s["exclusion"] and not v["exclusion"] and not s["abstained"] and not v["abstained"]
    }
    sensitivity = {
        metric: _summary(
            [d for i, d in deltas_by_metric[metric].items() if i in answered]
        ).to_dict()
        for metric in (PRIMARY, GUARDRAIL)
    }
    transitions: Counter[str] = Counter()
    for s, v in zip(b_samples, v_samples, strict=True):
        b_state = s["exclusion"] or s["population"]
        v_state = v["exclusion"] or v["population"]
        if b_state != v_state:
            transitions[f"{b_state} -> {v_state}"] += 1
    baseline_primary = metrics[PRIMARY]["baseline"]["mean"]
    dev_ids = [s["id"] for s in b_samples if s["split"] == "dev"]
    return {
        "format": COMPARISON_FORMAT,
        "version": COMPARISON_VERSION,
        "protocol_sha256": protocol_sha256(),
        "verdict": verdict.value,
        "reason": reason,
        "min_pairs": MIN_PAIRS,
        "noise": noise_values,
        "ceiling": baseline_primary is not None and baseline_primary >= CEILING,
        "metrics": metrics,
        "descriptive_metrics": list(DESCRIPTIVE),
        "sensitivity_answered_both": {"questions": len(answered), **sensitivity},
        "populations": {
            "baseline": dict(
                sorted(Counter(s["exclusion"] or s["population"] for s in b_samples).items())
            ),
            "variant": dict(
                sorted(Counter(s["exclusion"] or s["population"] for s in v_samples).items())
            ),
            "transitions": dict(sorted(transitions.items())),
        },
        "by_split": _breakdown(b_samples, deltas_by_metric, "split"),
        "by_lang": _breakdown(b_samples, deltas_by_metric, "lang"),
        "by_kind": _breakdown(b_samples, deltas_by_metric, "kind"),
        "dev_deltas": {
            i: {
                m: (round(deltas_by_metric[m][i], 6) if i in deltas_by_metric[m] else None)
                for m in METRICS
            }
            for i in dev_ids
        },
    }


def _num(value: object) -> str:
    return "null" if value is None else f"{value:+.3f}" if isinstance(value, float) else str(value)


def output_lines(result: Mapping[str, Any]) -> list[str]:
    """What ``compare`` prints: aggregates, and per-ID differences for dev only."""
    lines = [
        f"protocol {result['protocol_sha256'][:12]}; verdict inputs: {PRIMARY} (primary), "
        f"{GUARDRAIL} (guardrail)"
    ]
    for metric in METRICS:
        m = result["metrics"][metric]
        b, v = m["baseline"], m["variant"]
        flags = " [unreliable: NaN share]" if b["unreliable"] or v["unreliable"] else ""
        lines.append(
            f"{metric} ({m['role']}): baseline {_num(b['mean'])} ({b['n_valid']}/{b['eligible']}), "
            f"variant {_num(v['mean'])} ({v['n_valid']}/{v['eligible']}); pairs {m['pairs']}; "
            f"mean delta {_num(m['mean_delta'])}, median {_num(m['median_delta'])}, "
            f"95% CI [{_num(m['ci_low'])}, {_num(m['ci_high'])}]; better {m['better']}, "
            f"worse {m['worse']}, equal {m['equal']}; lost {m['lost'] or 'none'}{flags}"
        )
    for metric, n in result["noise"].items():
        lines.append(f"probe noise {metric}: {_num(n['noise'])} over {n['pairs']} pairs")
    s = result["sensitivity_answered_both"]
    lines.append(
        f"sensitivity (answered in both arms, {s['questions']} questions, descriptive): "
        + "; ".join(
            f"{m} mean delta {_num(s[m]['mean_delta'])} over {s[m]['pairs']} pairs"
            for m in (PRIMARY, GUARDRAIL)
        )
    )
    p = result["populations"]
    lines.append(
        f"populations baseline {p['baseline']}; variant {p['variant']}; "
        f"transitions {p['transitions'] or 'none'}"
    )
    for section in ("by_split", "by_lang", "by_kind"):
        for group, body in result[section].items():
            small = " [small n]" if body["small_n"] else ""
            lines.append(
                f"{section[3:]} {group} ({body['questions']} questions{small}, descriptive): "
                + "; ".join(
                    f"{m} {_num(body[m]['mean_delta'])} ({body[m]['pairs']})" for m in METRICS
                )
            )
    for question_id, deltas in result["dev_deltas"].items():
        lines.append(
            f"  dev {question_id}: " + ", ".join(f"{m} {_num(d)}" for m, d in deltas.items())
        )
    if result["ceiling"]:
        lines.append(
            f"note: the baseline's {PRIMARY} is >= {CEILING}: little room to rise (ceiling)"
        )
    lines.append(f"VERDICT: {result['verdict']} ({result['reason']})")
    return lines

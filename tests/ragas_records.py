"""Synthetic numeric records for the compare and report tests (no content: numbers and IDs).

18 eligible questions in a golden-like order: 12 dev (``d01``-``d12``) and 6 holdout
(``zz-hold-1``-``zz-hold-6``, interleaved), alternating languages and kinds. Every record is
built by the real :func:`src.evaluation.ragas_record.build_record`, with a provenance that
passes the comparability gate unless a test changes it.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from src.evaluation.ragas_metrics import SampleRow
from src.evaluation.ragas_protocol import (
    PROBE_METHOD,
    PROBE_SEED,
    PROTOCOL_VERSION,
    probe_ids,
    protocol_sha256,
)
from src.evaluation.ragas_record import build_record
from src.evaluation.ragas_scoring import METRICS, MetricOutcome

DEV = [f"d{i:02d}" for i in range(1, 13)]
HOLDOUT = [f"zz-hold-{i}" for i in range(1, 7)]
ELIGIBLE = [DEV[0], HOLDOUT[0], DEV[1], DEV[2], HOLDOUT[1], DEV[3], DEV[4], HOLDOUT[2], DEV[5],
            DEV[6], HOLDOUT[3], DEV[7], DEV[8], HOLDOUT[4], DEV[9], DEV[10], HOLDOUT[5],
            DEV[11]]  # fmt: skip
BASELINE_SETTINGS = "b" * 64
VARIANT_SETTINGS = "c" * 64
VARIANT_NAME = "topn8-ctx3200"
STARTED = "2026-12-12T00:00:00+00:00"


def split_of(question_id: str) -> str:
    return "holdout" if question_id.startswith("zz-hold") else "dev"


def rows(
    values: Mapping[str, Mapping[str, float | None]] | float,
    *,
    ids: list[str] | None = None,
    exclusions: Mapping[str, str] | None = None,
    abstained: frozenset[str] = frozenset(),
    causes: Mapping[tuple[str, str], str] | None = None,
) -> list[SampleRow]:
    """One row per ID; ``values`` per ID and metric (``None`` = NaN), or one value for all."""
    out = []
    for position, question_id in enumerate(ids or ELIGIBLE):
        exclusion = (exclusions or {}).get(question_id)
        outcomes = {}
        if exclusion is None:
            for metric in METRICS:
                value = values if isinstance(values, float) else values[question_id][metric]
                cause = None
                if value is None:
                    cause = (causes or {}).get((question_id, metric), "judge_timeout")
                outcomes[metric] = MetricOutcome(value, cause, 2, 10.0)
        out.append(
            SampleRow(
                id=question_id,
                split=split_of(question_id),
                lang="en" if position % 2 else "es",
                kind="explain" if position % 3 else "identifier",
                population="abstained" if question_id in abstained else "clean",
                abstained=question_id in abstained,
                complete=True,
                warnings=(),
                exclusion=exclusion,
                outcomes=outcomes,
            )
        )
    return out


def provenance(**changes: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "corpus_head": "5c288080" + "0" * 32,
        "node_digest": "0ddc4d1a" + "0" * 56,
        "retrieval_baseline_sha256": "d6228d97" + "0" * 56,
        "fingerprint_sha256": "8428bafe" + "0" * 56,
        "variant": "baseline",
        "retrieval_mode": "vector",
        "effective_settings_sha256": BASELINE_SETTINGS,
        "model_digest": "e8af2b09" + "0" * 56,
        "embedder_digest": "0a109f42" + "0" * 56,
        "judge": {"model": "qwen2.5-coder-7b-rag", "seed": 42, "num_ctx": 16384},
        "judge_digest": "e8af2b09" + "0" * 56,
        "judge_calls": {"ok": 162},
        "ragas_version": "0.4.4",
        "golden_sha256": "5c893b56" + "0" * 56,
        "references_sha256": "d4ab34d6" + "0" * 56,
        "ollama_version": "0.34.0",
        "harness_sha256": "a" * 64,
        "protocol_sha256": protocol_sha256(),
        "protocol_version": PROTOCOL_VERSION,
        "captures_sha256": "1" * 64,
        "perturbation": "none",
        "probe": False,
        "captures_from": False,
        "sessions": 1,
        "selected": 18,
        "started_utc": STARTED,
        "ended_utc": "2026-12-12T08:00:00+00:00",
    }
    base.update(changes)
    return base


def record(sample_rows: list[SampleRow], **changes: Any) -> dict[str, Any]:
    return build_record(provenance=provenance(**changes), rows=sample_rows, eligible_ids=ELIGIBLE)


def baseline_record(value: float = 0.6, **kw: Any) -> dict[str, Any]:
    return record(rows(value), **kw)


def variant_record(sample_rows: list[SampleRow], **changes: Any) -> dict[str, Any]:
    params = {"variant": VARIANT_NAME, "effective_settings_sha256": VARIANT_SETTINGS,
              "retrieval_mode": "vector", **changes}  # fmt: skip
    return record(sample_rows, **params)


def noise_record(
    values: Mapping[str, Mapping[str, float | None]] | float = 0.6, **changes: Any
) -> dict[str, Any]:
    ids = probe_ids([(i, split_of(i)) for i in ELIGIBLE])
    params = {
        "probe": True,
        "perturbation": PROBE_METHOD,
        "captures_from": True,
        "selected": 3,
        **changes,
    }
    if PROBE_METHOD == "seed" and "judge" not in changes:  # the probe's judge differs by seed
        params["judge"] = {**provenance()["judge"], "seed": PROBE_SEED}
    return build_record(
        provenance=provenance(**params), rows=rows(values, ids=ids), eligible_ids=ELIGIBLE
    )


def per_metric(**by_metric: float | None) -> dict[str, dict[str, float | None]]:
    """The same values for every ID, per metric (missing metrics are 0.6)."""
    return {i: {m: by_metric.get(m, 0.6) for m in METRICS} for i in ELIGIBLE}

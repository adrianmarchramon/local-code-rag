"""Phase 7, B5: the RAGAS evaluation end to end with the real model, on a synthetic repository.

Marked ``integration`` (``make test-integration``): needs Ollama with the configured models and
``strace``. Never the corpus, never the real index or records: a synthetic repository indexed
with the real embedder into a temporary store, a synthetic golden file of two questions (one
``explain``, one ``identifier``), synthetic references, and a frozen record of that synthetic
setup written by the existing ``--freeze`` (so the harness's fingerprint precondition holds).

``python -m src.evaluation.ragas_eval generate`` and ``judge`` run as the owner will run them,
each under ``strace -f -s 0 -e trace=network``: every destination must be loopback, no DNS,
nothing written under the temporary ``HOME``. Asserted: structure only (four outcomes per
question, each a value in [0, 1] or null with a known cause; the judge digest; the record),
never a text or an exact value. A summary (aggregates only) is written to
``RAGAS_INTEGRATION_REPORT`` if set.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest
from synthetic_generation_repo import FILES

from scripts.net_audit import summarize_strace
from src.evaluation.ragas_scoring import CAUSES, METRICS

ROOT = Path(__file__).resolve().parents[1]
HEAD = "1" * 40
pytestmark = pytest.mark.integration

QUESTIONS = [
    {
        "id": "syn-01", "split": "dev", "lang": "en", "kind": "explain", "mode": "explain",
        "query": "How is a celsius value converted to kelvin?",
        "expect_abstention": False, "expected_files": ["src/units/convert.py"],
    },
    {
        "id": "syn-02", "split": "dev", "lang": "es", "kind": "identifier", "mode": "explain",
        "query": "¿Qué función da formato a una temperatura para mostrarla?",
        "expect_abstention": False, "expected_files": ["src/units/display.py"],
    },
]  # fmt: skip
REFERENCES = {
    "syn-01": [
        "celsius_to_kelvin converts a celsius value to kelvin.",
        "celsius_to_kelvin adds 273.15 to the value.",
        "celsius_to_kelvin is defined in src/units/convert.py.",
    ],
    "syn-02": [
        "format_temperature da formato a una temperatura para mostrarla.",
        "format_temperature recibe el valor y la unidad.",
        "format_temperature muestra el valor con un decimal seguido de la unidad.",
    ],
}


def _tool(name: str) -> str:
    path = shutil.which(name)
    assert path is not None, f"{name} is required"
    return path


def _env(tmp: Path, **extra: str) -> dict[str, str]:
    home = tmp / "home"
    home.mkdir(exist_ok=True)
    return {
        "PATH": f"{Path(_tool('uv')).parent}:/usr/bin:/bin",
        "HOME": str(home),
        "ORT_DISABLE_TELEMETRY": "1",
        "RAGAS_DO_NOT_TRACK": "true",
        "LC_ALL": "C.UTF-8",
        **extra,
    }


def _run(
    args: list[str], env: dict[str, str], log: Path | None = None
) -> subprocess.CompletedProcess[str]:
    command = [sys.executable, *args]
    if log is not None:
        command = [
            _tool("strace"),
            "-f",
            "-qq",
            "-s",
            "0",
            "-e",
            "trace=network",
            "-o",
            str(log),
            *command,
        ]
    return subprocess.run(  # noqa: S603  # this interpreter, the project's modules, constant flags
        command, cwd=ROOT, env=env, capture_output=True, text=True, timeout=7200, check=False
    )


def test_the_four_metrics_with_the_real_model_on_a_synthetic_repository(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    for relative, text in FILES.items():
        (repo / relative).parent.mkdir(parents=True, exist_ok=True)
        (repo / relative).write_text(text, encoding="utf-8")
    (repo / ".git").mkdir()
    (repo / ".git" / "HEAD").write_text(HEAD + "\n", encoding="ascii")
    rules = tmp_path / "rules"
    rules.write_text("", encoding="utf-8")
    golden = tmp_path / "golden.json"
    golden_doc = {
        "format": "local-code-rag/generation-golden",
        "version": 1,
        "corpus_commit": HEAD,
        "queries": QUESTIONS,
    }
    golden.write_text(json.dumps(golden_doc), encoding="utf-8")
    references = tmp_path / "references.json"
    references.write_text(json.dumps({
        "format": "local-code-rag/ragas-references", "version": 1,
        "golden_sha256": hashlib.sha256(golden.read_bytes()).hexdigest(),
        "references": [{"id": k, "sentences": v} for k, v in REFERENCES.items()],
    }), encoding="utf-8")  # fmt: skip
    frozen, record, run = tmp_path / "frozen.json", tmp_path / "record.json", tmp_path / "run"
    env = _env(tmp_path, REPO_PATH=str(repo), INGEST_IGNORE_FILE=str(rules),
               VECTOR_STORE_DIR=str(tmp_path / "vs"))  # fmt: skip
    common = ["--golden", str(golden), "--frozen", str(frozen), "--repo", str(repo),
              "--rules-file", str(rules), "--run-dir", str(run)]  # fmt: skip
    report: dict[str, Any] = {}

    started = time.monotonic()
    built = _run(
        ["-m", "src.indexing.build_index", "--repo", str(repo), "--rules-file", str(rules)], env
    )
    assert built.returncode == 0, built.stdout[-400:]
    freeze = ["-m", "src.evaluation.generation", "--freeze", "--frozen", str(frozen)]
    froze = _run(
        [*freeze, "--golden", str(golden), "--repo", str(repo), "--rules-file", str(rules)], env
    )
    assert froze.returncode == 0, froze.stdout[-400:]
    report["setup_s"] = round(time.monotonic() - started, 1)

    started = time.monotonic()
    generated = _run(
        ["-m", "src.evaluation.ragas_eval", "generate", *common], env, tmp_path / "gen.strace"
    )
    report["generate_s"] = round(time.monotonic() - started, 1)
    assert generated.returncode == 0, generated.stdout[-600:]

    started = time.monotonic()
    judge_args = ["--references", str(references), "--record", str(record)]
    judged = _run(
        ["-m", "src.evaluation.ragas_eval", "judge", *common, *judge_args],
        env,
        tmp_path / "judge.strace",
    )
    report["judge_s"] = round(time.monotonic() - started, 1)
    assert judged.returncode == 0, judged.stdout[-600:]

    body = json.loads(record.read_text(encoding="utf-8"))
    assert body["partial"] is False
    assert [s["id"] for s in body["samples"]] == ["syn-01", "syn-02"]
    assert str(body["provenance"]["judge_digest"]).startswith("e8af2b09")
    assert body["provenance"]["ragas_version"] == "0.4.4"
    nan_by_cause: dict[str, int] = {}
    for sample in body["samples"]:
        assert sample["exclusion"] is None
        assert set(sample["metrics"]) == set(METRICS)
        for outcome in sample["metrics"].values():
            if outcome["value"] is None:
                assert outcome["cause"] in CAUSES
                nan_by_cause[outcome["cause"]] = nan_by_cause.get(outcome["cause"], 0) + 1
            else:
                assert 0.0 <= outcome["value"] <= 1.0
                assert outcome["cause"] is None
    report["nan_by_cause"] = nan_by_cause
    report["metric_seconds"] = {
        name: [s["metrics"][name]["seconds"] for s in body["samples"]] for name in METRICS
    }
    report["judge_calls"] = body["provenance"]["judge_calls"]
    for stage in ("gen", "judge"):
        summary = summarize_strace(
            (tmp_path / f"{stage}.strace").read_text(errors="replace").splitlines()
        )
        report[f"{stage}_network"] = {
            "calls": summary.calls, "other": dict(summary.other), "dns": summary.dns,
            "loopback": dict(summary.loopback), "findings": summary.findings,
        }  # fmt: skip
        assert summary.findings == 0, report[f"{stage}_network"]
    home_files = [p for p in (tmp_path / "home").rglob("*") if p.is_file()]
    report["home_files"] = len(home_files)
    assert home_files == []
    if os.environ.get("RAGAS_INTEGRATION_REPORT"):
        Path(os.environ["RAGAS_INTEGRATION_REPORT"]).write_text(json.dumps(report, indent=1))
    all_nan = [n for n in METRICS if all(s["metrics"][n]["value"] is None for s in body["samples"])]
    assert all_nan == [], f"a metric is NaN on every sample (a finding): {all_nan}"

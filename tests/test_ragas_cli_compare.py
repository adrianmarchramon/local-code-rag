"""Phase 7, Steps 6-7 (B3/B4): the ``compare`` and ``report`` commands of the CLI.

Hermetic: synthetic numeric records written to a temporary directory with the effective
settings the real configuration resolves to. Exit codes (0 verdict computed, 2 usage, 13 not
comparable), no option that changes the criterion, the report written deterministically, and,
in a fresh interpreter under the network guard, neither ``ragas`` nor LangChain nor ``openai``
loaded and no network attempt.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from ragas_records import (
    HOLDOUT,
    baseline_record,
    noise_record,
    per_metric,
    rows,
    variant_record,
)

from src.evaluation import ragas_eval
from src.evaluation.ragas_protocol import PRIMARY
from src.evaluation.ragas_record import render_record
from src.evaluation.ragas_variant import BASELINE, effective_settings_sha256, parse_variant, resolve

ROOT = Path(__file__).resolve().parents[1]
REAL_BASE = effective_settings_sha256(*resolve(BASELINE))
REAL_VARIANT = effective_settings_sha256(
    *resolve(parse_variant(ragas_eval.DEFAULT_VARIANT.read_bytes()))
)


def _write(tmp_path: Path, **records: dict[str, Any]) -> dict[str, Path]:
    paths = {}
    for name, record in records.items():
        paths[name] = tmp_path / f"{name}.json"
        paths[name].write_text(render_record(record), encoding="utf-8")
    return paths


def _records(tmp_path: Path, variant_changes: dict[str, Any] | None = None) -> dict[str, Path]:
    values = per_metric()
    for question_id in values:
        values[question_id][PRIMARY] = 0.75
    base = baseline_record(effective_settings_sha256=REAL_BASE)
    var = variant_record(
        rows(values), effective_settings_sha256=REAL_VARIANT, **(variant_changes or {})
    )
    noise = noise_record(effective_settings_sha256=REAL_BASE)
    return _write(tmp_path, baseline=base, variant=var, noise=noise)


def _args(paths: dict[str, Path]) -> list[str]:
    return [f"--{name}={path}" for name, path in paths.items()]


def test_compare_prints_the_verdict_and_never_the_holdout(tmp_path: Path) -> None:
    out = io.StringIO()
    code = ragas_eval.main(["compare", *_args(_records(tmp_path))], stdout=out)
    text = out.getvalue()
    assert code == 0, text
    assert "VERDICT: improvement" in text
    assert text.rstrip().endswith("RESULT: OK (verdict computed: improvement)")
    assert not any(h in text for h in HOLDOUT)


def test_compare_refuses_records_that_are_not_comparable(tmp_path: Path) -> None:
    out = io.StringIO()
    paths = _records(tmp_path, {"harness_sha256": "f" * 64})
    assert ragas_eval.main(["compare", *_args(paths)], stdout=out) == 13
    assert "differs: harness_sha256" in out.getvalue()


def test_compare_refuses_a_malformed_record(tmp_path: Path) -> None:
    paths = _records(tmp_path)
    broken = json.loads(paths["variant"].read_text())
    del broken["samples"]
    paths["variant"].write_text(json.dumps(broken))
    out = io.StringIO()
    assert ragas_eval.main(["compare", *_args(paths)], stdout=out) == 13
    assert "differs: structure" in out.getvalue()


def test_compare_needs_readable_records(tmp_path: Path) -> None:
    paths = _records(tmp_path)
    paths["noise"] = tmp_path / "missing.json"
    out = io.StringIO()
    assert ragas_eval.main(["compare", *_args(paths)], stdout=out) == 2


def test_no_option_changes_the_criterion() -> None:
    parser = ragas_eval._parser()
    commands = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    for name, extra in (("compare", set()), ("report", {"--out"})):
        options = {o for a in commands.choices[name]._actions for o in a.option_strings}
        assert options == {"-h", "--help", "--baseline", "--variant", "--noise",
                           "--variant-file", *extra}  # fmt: skip
    with pytest.raises(SystemExit):
        parser.parse_args(["compare", "--min-effect", "0.01"])


def test_report_is_written_deterministically(tmp_path: Path) -> None:
    paths = _records(tmp_path)
    report = tmp_path / "report.md"
    for _ in range(2):
        out = io.StringIO()
        assert ragas_eval.main(["report", *_args(paths), f"--out={report}"], stdout=out) == 0
    first = report.read_bytes()
    out = io.StringIO()
    assert ragas_eval.main(["report", *_args(paths), f"--out={report}"], stdout=out) == 0
    assert report.read_bytes() == first
    assert b"Verdict `improvement`" in first
    assert not any(h.encode() in first for h in HOLDOUT)
    assert oct(report.stat().st_mode & 0o777) == "0o644"


def test_report_of_the_baseline_alone_and_variant_without_probe(tmp_path: Path) -> None:
    paths = _records(tmp_path)
    report = tmp_path / "report.md"
    out = io.StringIO()
    assert (
        ragas_eval.main(
            ["report", f"--baseline={paths['baseline']}", f"--out={report}"], stdout=out
        )
        == 0
    )
    assert "Baseline only" in report.read_text()
    out = io.StringIO()
    code = ragas_eval.main(
        ["report", f"--baseline={paths['baseline']}", f"--variant={paths['variant']}",
         f"--out={tmp_path / 'other.md'}"],
        stdout=out,
    )  # fmt: skip
    assert code == 2
    assert "go together" in out.getvalue()


def test_compare_and_report_load_no_framework_and_touch_no_network(tmp_path: Path) -> None:
    paths = _records(tmp_path)
    probe = (
        "import sys\n"
        "from src.network_guard import NetworkGuard\n"
        "from src.evaluation import ragas_eval\n"
        "with NetworkGuard() as guard:\n"
        f"    a = ragas_eval.main(['compare', *{_args(paths)!r}])\n"
        f"    b = ragas_eval.main(['report', *{_args(paths)!r}, '--out={tmp_path / 'r.md'}'])\n"
        "loaded = [m for m in ('ragas', 'langchain_core', 'langchain', 'openai', 'instructor')"
        " if m in sys.modules]\n"
        "print('RESULT', a, b, len(guard.violations), loaded)\n"
    )
    # a hostile environment and a .env in the working directory: without effect here
    work, home = tmp_path / "work", tmp_path / "home"
    work.mkdir()
    home.mkdir()
    (work / ".env").write_text("OPENAI_API_KEY=sk-x\nOLLAMA_HOST=http://203.0.113.9:11434\n")
    hostile = {
        "OPENAI_API_KEY": "sk-x", "OPENAI_BASE_URL": "http://203.0.113.9/v1",
        "LANGCHAIN_TRACING_V2": "true", "LANGSMITH_API_KEY": "x", "HF_ENDPOINT": "http://203.0.113.9",
        "HTTP_PROXY": "http://203.0.113.9:3128", "HTTPS_PROXY": "http://203.0.113.9:3128",
        "ALL_PROXY": "http://203.0.113.9:1080", "OLLAMA_HOST": "http://203.0.113.9:11434",
    }  # fmt: skip  # a socks5:// proxy stops any import of `ollama` instead (section 21.13)
    env = {"PATH": os.environ.get("PATH", ""), "HOME": str(home), "PYTHONPATH": str(ROOT),
           "ORT_DISABLE_TELEMETRY": "1", **hostile}  # fmt: skip
    done = subprocess.run(  # noqa: S603  # this interpreter, a constant program
        [sys.executable, "-c", probe], cwd=work, env=env, capture_output=True, text=True,
        check=False, timeout=300,
    )  # fmt: skip
    assert done.stdout.strip().splitlines()[-1:] == ["RESULT 0 0 0 []"], done.stderr[-600:]
    assert [f for f in home.rglob("*") if f.is_file()] == []

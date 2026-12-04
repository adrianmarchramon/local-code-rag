"""Phase 5, Step 8 (B5): the generation evaluation, hermetic (fake embedder and fake LLM).

The scoring is checked against an example computed by hand; the run against a synthetic
repository and synthetic questions (never the owner's file, never the corpus). Records are
written to temporary paths only, never to ``eval/``.
"""

from __future__ import annotations

import json
import logging
import stat
from collections.abc import Iterator
from io import StringIO
from pathlib import Path
from typing import Any

import pytest
from fake_llm import FakeLLM
from synthetic_generation_repo import TARGET, IndexedRepo, index_repo, n_of

from src.errors import GenerationTimeoutError, OllamaUnavailableError
from src.evaluation import generation as module
from src.evaluation.generation import (
    Mark,
    QuestionResult,
    all_met,
    diagnostics,
    fingerprint,
    fingerprint_sha256,
    score,
    verdict_record,
)
from src.generation.types import AnswerMode, GenerationSettings, ModeLimits, Prompt
from src.indexing.loading import LoadResult

SHA = "e" * 40
SENTINEL = "zqsentineleval6404"
DIGEST = "d" * 64


# --- scoring, by hand ----------------------------------------------------------------------------


def r(
    qid: str,
    kind: str = "explain",
    *,
    split: str = "dev",
    status: str | None = "answered",
    error: str | None = None,
    invalid: int = 0,
    cited: bool = True,
    in_context: bool = True,
    checked: int = 0,
    failed: int = 0,
    blocks: int = 0,
) -> QuestionResult:
    return QuestionResult(
        id=qid,
        split=split,
        kind=kind,
        lang="en",
        mode="code" if kind == "code" else "explain",
        status=None if error else status,
        error=error,
        warnings=(),
        valid_citations=1 if cited else 0,
        invalid_citations=invalid,
        expected_in_context=in_context,
        expected_cited=cited and kind != "no_answer",
        python_checked=checked,
        python_failed=failed,
        code_blocks=blocks,
        complete=error is None,
        sources=4,
        omitted=0,
        prompt_eval_count=900,
        eval_count=60,
        first_token_ms=1000.0,
        seconds=10.0,
    )


HAND = [
    r("a1"),
    r("a2", "identifier", invalid=1, cited=False),
    r("a3", status="abstained", cited=False),  # a false abstention
    r("a4", "code", checked=1, blocks=1),
    r("a5", "code", blocks=0),  # code answered without a block: a Python failure
    r("a6", "code", error="GENERATION_TIMEOUT"),
    r("n1", "no_answer", status="abstained", cited=False),
    r("n2", "no_answer", status="answered", cited=False, split="holdout"),
    r("n3", "no_answer", status="abstained", cited=False, split="holdout"),
    r("a7", checked=1, failed=1, blocks=1, split="holdout"),
]
MARKS = {
    "a1": Mark(True, True),
    "a2": Mark(True, False),
    "a3": Mark(False, False),
    "a4": Mark(True, True),
    "a5": Mark(True, True),
    "a6": Mark(True, True),  # irrelevant: an error is a failure
    "n1": Mark(False, False),  # irrelevant: an expected abstention is correct
    "n2": Mark(False, False),
    "n3": Mark(True, True),
    "a7": Mark(True, True),
}


def test_the_metrics_match_the_hand_computation() -> None:
    metrics = score(HAND, MARKS)

    expected = {
        # name: (passed, total, met)
        "valid_citations": (8, 10, False),  # a2 has an invalid number, a6 failed
        "expected_file_cited": (4, 7, False),  # a1 a4 a5 a7 of a1..a7
        "abstention": (2, 3, True),  # n1 n3 of n1..n3: 2/3 >= 4/6
        "no_false_abstention": (5, 7, False),  # a3 abstained and a6 failed: 2/7 > 20%
        "python_parses": (1, 4, False),  # a4 only: a5 no block, a6 failed, a7 does not parse
        # amended 2026-12-03: code questions are reported apart, with no target
        "owner_verdict": (4, 7, False),  # a1 a7 + n1 n3 (expected abstentions) of 7: 57%
        "owner_verdict_code": (2, 3, None),  # a4 a5 of a4..a6 (a6 failed)
    }
    assert {k: (m.passed, m.total, m.met) for k, m in metrics.items()} == expected
    assert metrics["abstention"].value == pytest.approx(2 / 3)
    assert not all_met(metrics)


@pytest.mark.parametrize(
    ("passed", "total", "met"),
    [(5, 6, True), (4, 5, True), (3, 4, False), (2, 2, True), (1, 2, False)],
)
def test_the_amended_python_target_is_80_percent(passed: int, total: int, met: bool) -> None:
    results = [
        r(f"c{i}", "code", checked=1, blocks=1, failed=int(i >= passed)) for i in range(total)
    ]

    metric = score(results)["python_parses"]

    assert (metric.passed, metric.total, metric.met) == (passed, total, met)
    assert metric.target == ">= 80% (amended 2026-12-02; was 100%)"


def test_a_clean_run_meets_every_target() -> None:
    clean = [
        r("a1"),
        r("a2", "code", checked=1, blocks=1),
        r("n1", "no_answer", status="abstained"),
    ]
    marks = {"a1": Mark(True, True), "a2": Mark(True, True), "n1": Mark(False, False)}

    metrics = score(clean, marks)

    assert all(m.met for name, m in metrics.items() if name != "owner_verdict_code")
    assert metrics["owner_verdict_code"].met is None  # no target: code mode is experimental
    assert all_met(metrics)


@pytest.mark.parametrize(("right", "met"), [(7, True), (6, False)])
def test_the_amended_owner_verdict_leaves_code_out_and_reports_it_apart(
    right: int, met: bool
) -> None:
    others = [r(f"e{i}") for i in range(9)] + [r("n1", "no_answer", status="abstained")]
    code = [r(f"c{i}", "code", checked=1, blocks=1) for i in range(6)]
    marks = {x.id: Mark(i < right - 1, True) for i, x in enumerate(others)}  # n1 is right anyway
    marks |= {x.id: Mark(False, True) for x in code}  # every code answer wrong

    metrics = score([*others, *code], marks)

    verdict, apart = metrics["owner_verdict"], metrics["owner_verdict_code"]
    assert (verdict.passed, verdict.total, verdict.met) == (right, 10, met)
    assert verdict.target == ">= 70% of explain, identifier, no_answer (amended 2026-12-03)"
    assert (apart.passed, apart.total, apart.met) == (0, 6, None)
    assert apart.target.startswith("reported apart, no target")
    assert all_met(metrics) is met
    assert metrics["python_parses"].total == 6  # the automatic targets still cover code


def test_without_marks_there_is_no_owner_verdict_and_empty_sets_are_not_applicable() -> None:
    metrics = score([r("n1", "no_answer", status="abstained")])

    assert "owner_verdict" not in metrics
    assert metrics["expected_file_cited"].met is None
    assert metrics["expected_file_cited"].value is None
    assert all_met(metrics)


def test_diagnostics_separate_retrieval_from_generation() -> None:
    results = [r("a1", in_context=False, cited=False), r("a2"), r("a3", error="CONTEXT_BUDGET")]

    found = diagnostics(results)

    assert found["expected_file_in_context"] == 2
    assert found["answerable"] == 3
    assert found["errors"] == {"CONTEXT_BUDGET": 1}
    assert found["seconds_total"] == 30.0


@pytest.mark.parametrize(("calibrations", "passed"), [(0, True), (1, False)])
def test_the_holdout_must_also_pass_when_dev_was_calibrated(
    calibrations: int, passed: bool
) -> None:
    results = [
        *[r(f"d{i}") for i in range(30)],
        r("n1", "no_answer", status="abstained"),
        r("h1", split="holdout"),
        r("h2", split="holdout", cited=False),  # all: 31/32 cite; holdout: 1/2 < 80%
    ]
    marks = {x.id: Mark(True, True) for x in results}

    record = verdict_record(results, marks, {"calibration_iterations": calibrations})

    assert record["checks"] == {"all_targets_met": True, "holdout_targets_met": False}
    assert record["holdout_required"] is (calibrations > 0)
    assert record["passed"] is passed


def test_the_owner_can_require_the_holdout_without_calibrations() -> None:
    results = [
        *[r(f"d{i}") for i in range(30)],
        r("n1", "no_answer", status="abstained"),
        r("h1", split="holdout"),
        r("h2", split="holdout", cited=False),  # holdout: 1/2 cite
    ]
    marks = {x.id: Mark(True, True) for x in results}
    frozen = module.freeze_record({"x": 1}, 0, require_holdout=True)

    record = verdict_record(results, marks, frozen)

    assert frozen["holdout_required"] is True
    assert module.freeze_record({"x": 1}, 0)["holdout_required"] is False
    assert module.freeze_record({"x": 1}, 1)["holdout_required"] is True
    assert record["holdout_required"] is True
    assert record["passed"] is False


def test_the_verdict_record_names_no_question() -> None:
    record = verdict_record(HAND, MARKS, {"calibration_iterations": 0, "fingerprint_sha256": "f"})

    text = json.dumps(record)
    assert all(f'"{x.id}"' not in text for x in HAND)
    assert record["questions"] == {"all": 10, "dev": 7, "holdout": 3}


SETTINGS = GenerationSettings(
    "fake-llm",
    16384,
    42,
    1600,
    3.0,
    2000,
    ModeLimits(384, 360.0, 600.0),
    ModeLimits(768, 480.0, 900.0),
)


def _fp(**changes: Any) -> dict[str, object]:
    values: dict[str, Any] = {
        "settings": SETTINGS,
        "model_digest": DIGEST,
        "embedder_digest": "b" * 64,
        "node_digest": "c" * 64,
        "corpus_head": SHA,
        "questions_sha256": "q" * 64,
    }
    values.update(changes)
    return fingerprint(**values)


def test_the_fingerprint_moves_with_every_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    code = tmp_path / "generation"
    code.mkdir()
    (code / "prompt.py").write_text("RULES = 'a'\n", encoding="utf-8")
    monkeypatch.setattr(module, "GENERATION_DIR", code)
    base = fingerprint_sha256(_fp())

    assert fingerprint_sha256(_fp()) == base
    from dataclasses import replace

    for changed in (
        _fp(settings=replace(SETTINGS, seed=7)),
        _fp(model_digest="0" * 64),
        _fp(embedder_digest="1" * 64),
        _fp(node_digest="2" * 64),
        _fp(corpus_head="f" * 40),
        _fp(questions_sha256="z" * 64),
    ):
        assert fingerprint_sha256(changed) != base
    (code / "prompt.py").write_text("RULES = 'b'\n", encoding="utf-8")
    assert fingerprint_sha256(_fp()) != base


# --- the run ----------------------------------------------------------------------------------


def _question(qid: str, split: str, kind: str, query: str) -> dict[str, object]:
    return {
        "id": qid,
        "split": split,
        "lang": "en",
        "kind": kind,
        "mode": "code" if kind == "code" else "explain",
        "query": f"{query} {SENTINEL}",
        "expect_abstention": kind == "no_answer",
        "expected_files": [] if kind == "no_answer" else [TARGET],
    }


QUESTIONS = [
    _question("d1", "dev", "explain", "how is a celsius value converted to kelvin"),
    _question("d2", "dev", "identifier", "what does celsius_to_kelvin return"),
    _question("d3", "dev", "code", "write kelvin_to_celsius like celsius_to_kelvin"),
    _question("d4", "dev", "no_answer", "which database engine stores the rows"),
    _question("h1", "holdout", "explain", "what is added to a celsius value"),
    _question("h2", "holdout", "no_answer", "which message broker is used"),
]


def _reply(prompt: Prompt) -> str:
    if "database" in prompt.user or "broker" in prompt.user:
        return "INSUFFICIENT_CONTEXT: not in the snippets."
    n = n_of(prompt, TARGET)
    if prompt.mode is AnswerMode.CODE:
        return (
            f"Like [{n}]:\n```python\ndef kelvin_to_celsius(value):\n    return value - 273.15\n```"
        )
    return f"It adds 273.15 [{n}]."


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[IndexedRepo]:
    yield from index_repo(tmp_path, monkeypatch, head=SHA)


@pytest.fixture
def paths(tmp_path: Path) -> dict[str, Path]:
    golden = tmp_path / "golden.json"
    document = {
        "version": 1,
        "format": "local-code-rag/generation-golden",
        "corpus_commit": SHA,
        "queries": QUESTIONS,
    }
    golden.write_text(json.dumps(document), encoding="utf-8")
    return {
        "golden": golden,
        "review": tmp_path / "review",
        "frozen": tmp_path / "frozen.json",
        "verdict": tmp_path / "verdict.json",
    }


def _main(
    repo: IndexedRepo, paths: dict[str, Path], *args: str, llm: FakeLLM | None = None
) -> tuple[int, str]:
    out = StringIO()
    code = module.main(
        [
            "--golden",
            str(paths["golden"]),
            "--frozen",
            str(paths["frozen"]),
            "--verdict",
            str(paths["verdict"]),
            "--repo",
            str(repo.root),
            "--rules-file",
            str(repo.rules),
            *args,
        ],
        stdout=out,
        llm=llm if llm is not None else FakeLLM([_reply]),
        model_digest=DIGEST,
    )
    return code, out.getvalue()


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def test_a_dev_run_prints_ids_only_and_keeps_text_in_the_private_review(
    repo: IndexedRepo, paths: dict[str, Path], caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    llm = FakeLLM([_reply])

    code, out = _main(repo, paths, "--review-dir", str(paths["review"]), llm=llm)

    assert code == 0
    assert llm.calls == 4
    assert [line.split()[0] for line in out.splitlines()[:4]] == ["d1", "d2", "d3", "d4"]
    assert "h1" not in out
    assert "[OK] expected_file_cited  3/3 = 1.000" in out
    assert "[OK] abstention           1/1" in out
    assert SENTINEL not in out
    assert all(SENTINEL not in json.dumps(x.__dict__, default=str) for x in caplog.records)
    review = paths["review"]
    assert _mode(review) == 0o700
    assert _mode(review / "questions" / "d1.txt") == 0o600
    assert SENTINEL in (review / "questions" / "d1.txt").read_text(encoding="utf-8")
    assert _mode(review / "state" / "d1.json") == 0o600
    marks = json.loads((review / "marks.json").read_text(encoding="utf-8"))
    assert [m["id"] for m in marks] == ["d1", "d2", "d3", "d4"]
    assert all(m["correct"] is None for m in marks)


def test_a_run_resumes_only_with_the_same_fingerprint(
    repo: IndexedRepo, paths: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    first = _main(repo, paths, "--review-dir", str(paths["review"]))
    again_llm = FakeLLM([_reply])
    again = _main(repo, paths, "--review-dir", str(paths["review"]), llm=again_llm)

    assert again_llm.calls == 0
    assert again[1] == first[1]

    monkeypatch.setattr(module, "fingerprint_sha256", lambda record: "changed")
    changed_llm = FakeLLM([_reply])
    _main(repo, paths, "--review-dir", str(paths["review"]), llm=changed_llm)
    assert changed_llm.calls == 4


def test_the_holdout_needs_the_frozen_fingerprint(
    repo: IndexedRepo, paths: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    review = ("--review-dir", str(paths["review"]))

    assert _main(repo, paths, "--split", "holdout", *review)[0] == 13
    assert _main(repo, paths, "--freeze")[0] == 0
    assert _main(repo, paths, "--freeze")[0] == 13  # never overwritten silently
    assert _main(repo, paths, "--freeze", "--overwrite", "--require-holdout")[0] == 0
    frozen = json.loads(paths["frozen"].read_text(encoding="utf-8"))
    assert frozen["calibration_iterations"] == 0
    assert frozen["holdout_required"] is True
    code, out = _main(repo, paths, "--split", "all", *review)
    assert code == 0
    assert "h1" not in out
    assert "h2" not in out
    assert "holdout (2 questions, aggregates only):" in out

    monkeypatch.setattr(module, "fingerprint_sha256", lambda record: "changed")
    assert _main(repo, paths, "--split", "holdout", *review)[0] == 13


def test_judge_needs_every_mark_and_writes_aggregates_only(
    repo: IndexedRepo, paths: dict[str, Path]
) -> None:
    review = ("--review-dir", str(paths["review"]))
    _main(repo, paths, "--freeze")
    _main(repo, paths, "--split", "all", *review)

    code, out = _main(repo, paths, "--judge", *review)
    assert code == 2
    assert "marks.json lacks true/false marks for 6 IDs" in out

    marks_path = paths["review"] / "marks.json"
    marks = json.loads(marks_path.read_text(encoding="utf-8"))
    for mark in marks:
        mark.update(correct=True, grounded=True)
    marks_path.write_text(json.dumps(marks), encoding="utf-8")

    code, out = _main(repo, paths, "--judge", *review)
    assert code == 0
    assert out.endswith("RESULT: PASS (key test of generation)\n")
    record = json.loads(paths["verdict"].read_text(encoding="utf-8"))
    assert record["passed"] is True
    assert record["questions"] == {"all": 6, "dev": 4, "holdout": 2}
    assert SENTINEL not in json.dumps(record)
    assert _main(repo, paths, "--judge", *review)[0] == 13  # the verdict is never overwritten


def test_a_deadline_is_a_scored_failure_and_the_run_goes_on(
    repo: IndexedRepo, paths: dict[str, Path]
) -> None:
    llm = FakeLLM([GenerationTimeoutError("total"), _reply])

    code, out = _main(repo, paths, "--review-dir", str(paths["review"]), llm=llm)

    assert code == 0
    assert out.splitlines()[0].split()[4] == "GENERATION_TIMEOUT"
    state = json.loads((paths["review"] / "state" / "d1.json").read_text(encoding="utf-8"))
    assert state["result"]["error"] == "GENERATION_TIMEOUT"


def test_an_infrastructure_failure_aborts_without_scoring(
    repo: IndexedRepo, paths: dict[str, Path]
) -> None:
    llm = FakeLLM([_reply, OllamaUnavailableError("http://localhost:11434")])

    code, out = _main(repo, paths, "--review-dir", str(paths["review"]), llm=llm)

    assert code == 11
    assert "expected_file_cited" not in out
    assert (paths["review"] / "state" / "d1.json").exists()
    assert not (paths["review"] / "state" / "d2.json").exists()


def test_a_replaced_index_aborts_between_questions(
    repo: IndexedRepo, paths: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(LoadResult, "is_current", lambda self: False)

    code, _ = _main(repo, paths, "--review-dir", str(paths["review"]))

    assert code == 35


@pytest.mark.parametrize("where", ["inside_project", "missing"])
def test_the_review_dir_is_mandatory_and_outside_the_repositories(
    repo: IndexedRepo, paths: dict[str, Path], where: str
) -> None:
    args = () if where == "missing" else ("--review-dir", str(module._PROJECT_ROOT / "eval" / "x"))

    code, out = _main(repo, paths, *args)

    assert code == 2
    assert not (module._PROJECT_ROOT / "eval" / "x").exists()
    assert "--review-dir" in out


def test_questions_for_another_commit_are_refused(
    repo: IndexedRepo, paths: dict[str, Path]
) -> None:
    document = json.loads(paths["golden"].read_text(encoding="utf-8"))
    document["corpus_commit"] = "0" * 40
    paths["golden"].write_text(json.dumps(document), encoding="utf-8")

    code, out = _main(repo, paths, "--review-dir", str(paths["review"]))

    assert code == 13
    assert "corpus_commit" in out


# --- --check-frozen (Phase 6: make check-fingerprint) -------------------------------------------


def _check(repo: IndexedRepo, paths: dict[str, Path], *, digest: str = DIGEST) -> tuple[int, str]:
    out = StringIO()
    code = module.main(
        [
            "--check-frozen",
            "--golden",
            str(paths["golden"].with_name("absent-golden.json")),  # never opened
            "--frozen",
            str(paths["frozen"]),
            "--repo",
            str(repo.root),
            "--rules-file",
            str(repo.rules),
        ],
        stdout=out,
        llm=FakeLLM([_reply]),
        model_digest=digest,
    )
    return code, out.getvalue()


def test_check_frozen_passes_part_by_part_without_the_golden_file(
    repo: IndexedRepo, paths: dict[str, Path]
) -> None:
    assert _main(repo, paths, "--freeze")[0] == 0
    frozen = json.loads(paths["frozen"].read_text(encoding="utf-8"))

    code, out = _check(repo, paths)

    assert code == 0
    assert out.count("✔") == len(frozen["fingerprint"]) == 9
    assert "✖" not in out
    assert f"fingerprint {frozen['fingerprint_sha256']}" in out
    assert out.rstrip().endswith("RESULT: OK (the current fingerprint equals the frozen one)")
    assert SENTINEL not in out


def test_check_frozen_names_the_part_that_differs(
    repo: IndexedRepo, paths: dict[str, Path]
) -> None:
    assert _main(repo, paths, "--freeze")[0] == 0

    code, out = _check(repo, paths, digest="f" * 64)

    assert code == 13
    differing = [line for line in out.splitlines() if line.startswith("  ✖")]
    assert len(differing) == 1
    assert "model_digest" in differing[0]
    assert "RESULT: FAIL (exit 13" in out


def test_check_frozen_without_a_record_is_a_mismatch(
    repo: IndexedRepo, paths: dict[str, Path]
) -> None:
    code, out = _check(repo, paths)

    assert code == 13
    assert "does not exist" in out


def test_part_digest_is_short_and_canonical() -> None:
    assert module.part_digest({"b": 1, "a": 2}) == module.part_digest({"a": 2, "b": 1})
    assert len(module.part_digest("x")) == 8

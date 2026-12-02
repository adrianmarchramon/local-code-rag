"""Phase 5, Step 8 (B1): the owner's generation questions, parsed and checked on synthetic
files only (never the owner's file). Every question carries a sentinel that must never reach
an error, the output, the logs or a ``repr``."""

from __future__ import annotations

import copy
import json
import logging
import math
from collections.abc import Callable
from io import StringIO
from pathlib import Path
from typing import Any

import pytest

from src.errors import GoldenQueriesError
from src.evaluation import generation_golden as module
from src.evaluation.generation_golden import (
    GenerationGolden,
    parse_generation_golden,
    quota_report,
    repository_problems,
)
from src.generation.types import AnswerMode, GenerationSettings, ModeLimits

ROOT = Path(__file__).resolve().parents[1]
SENTINEL = "zqsentinelgolden6101"
SHA = "c" * 40
SETTINGS = GenerationSettings(
    "m", 16384, 42, 1600, 3.0, 2000, ModeLimits(384, 360.0, 600.0), ModeLimits(768, 480.0, 900.0)
)
FILES = {
    "src/units.py": "def celsius_to_kelvin(value):\n    return value + 273.15\n",
    "src/ledger.py": "def balance(entries):\n    return sum(entries)\n",
    "docs/guide.md": "# Guide\n\nHow the units are converted.\n",
}


def _question(n: int, split: str, lang: str, kind: str) -> dict[str, Any]:
    no_answer = kind == "no_answer"
    return {
        "id": f"g{n:02d}",
        "split": split,
        "lang": lang,
        "kind": kind,
        "mode": "code" if kind == "code" else "explain",
        "query": f"question {n} about the code {SENTINEL}?",
        "expect_abstention": no_answer,
        "expected_files": [] if no_answer else ["src/units.py"],
    }


def _valid_document() -> dict[str, Any]:
    """24 questions meeting every Gate 1 quota (8 holdout, 6 no_answer, 2 in holdout)."""
    plan = [
        *[("dev", "en", "explain")] * 3,
        *[("dev", "es", "explain")] * 2,
        *[("dev", "en", "identifier")] * 2,
        *[("dev", "es", "identifier")] * 2,
        *[("dev", "en", "code")] * 3,
        *[("dev", "es", "no_answer")] * 2,
        *[("dev", "en", "no_answer")] * 2,
        ("holdout", "en", "explain"),
        ("holdout", "es", "explain"),
        ("holdout", "es", "identifier"),
        ("holdout", "en", "identifier"),
        ("holdout", "en", "code"),
        ("holdout", "es", "code"),
        ("holdout", "en", "no_answer"),
        ("holdout", "es", "no_answer"),
    ]
    queries = [_question(n, *item) for n, item in enumerate(plan, start=1)]
    return {
        "version": 1,
        "format": "local-code-rag/generation-golden",
        "corpus_commit": SHA,
        "queries": queries,
    }


def _bytes(document: object) -> bytes:
    return json.dumps(document).encode("utf-8")


def _parse(document: object) -> GenerationGolden:
    return parse_generation_golden(_bytes(document), settings=SETTINGS)


# --- the parser ----------------------------------------------------------------------------------


def test_the_versioned_example_passes_the_parser() -> None:
    data = (ROOT / "eval" / "generation_golden.example.json").read_bytes()

    golden = parse_generation_golden(data, settings=SETTINGS)

    assert [q.id for q in golden.questions] == ["gen-ex-01", "gen-ex-02", "gen-ex-03", "gen-ex-04"]
    assert golden.questions[2].mode is AnswerMode.CODE
    assert golden.questions[3].answerable is False
    assert golden.questions[1].notes is not None
    assert len(golden.in_split("holdout")) == 2


def test_a_valid_file_parses_in_order_and_hides_its_text() -> None:
    golden = _parse(_valid_document())

    assert len(golden.questions) == 24
    assert golden.corpus_commit == SHA
    assert len(golden.sha256) == 64
    assert len(golden.in_split("dev")) + len(golden.in_split("holdout")) == 24
    assert golden.in_split("all") == golden.questions
    assert SENTINEL not in repr(golden)


def _edit(change: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
    document = copy.deepcopy(_valid_document())
    change(document)
    return document


def _set(key: str, value: object, index: int = 0) -> Callable[[dict[str, Any]], None]:
    def change(document: dict[str, Any]) -> None:
        document["queries"][index][key] = value

    return change


def _top(key: str, value: object) -> Callable[[dict[str, Any]], None]:
    def change(document: dict[str, Any]) -> None:
        document[key] = value

    return change


@pytest.mark.parametrize(
    ("change", "fragment"),
    [
        (_top("version", 2), "version must be 1"),
        (_top("version", True), "version must be 1"),
        (_top("format", "other"), "format must be"),
        (_top("corpus_commit", "C" * 40), "corpus_commit"),
        (_top("corpus_commit", "c" * 39), "corpus_commit"),
        (_top("queries", []), "non-empty list"),
        (_top("extra", 1), "must be an object with keys"),
        (_set("id", "-bad"), "query #1: id must match"),
        (_set("id", "g02"), "query 'g02': id is repeated"),
        (_set("split", "test"), "query 'g01': split must be one of"),
        (_set("lang", "fr"), "lang must be one of"),
        (_set("kind", "concept"), "kind must be one of"),
        (_set("mode", "chat"), "mode must be one of"),
        (_set("query", "   "), "query must be a non-empty string"),
        (_set("query", 7), "query must be a non-empty string"),
        (_set("query", "REPLACE_WITH_THE_QUESTION"), "query looks like a template placeholder"),
        (_set("query", "<your question here>"), "query looks like a template placeholder"),
        (_set("query", "TODO write it " + SENTINEL), "query looks like a template placeholder"),
        (_set("query", SENTINEL + "x" * 2000), "query is longer than MAX_QUESTION_CHARS (2000)"),
        (_set("notes", "TBD"), "notes looks like a template placeholder"),
        (_set("notes", 3), "notes must be a non-empty string"),
        (_set("expect_abstention", "false"), "expect_abstention must be true or false"),
        (_set("expect_abstention", True), "expect_abstention must be true exactly for no_answer"),
        (_set("expected_files", "src/units.py"), "expected_files must be a list of paths"),
        (_set("expected_files", ["a.py", "a.py"]), "expected_files has a repeated path"),
        (_set("expected_files", ["/abs/a.py"]), "expected_files[0] must be a repository-relative"),
        (_set("expected_files", ["src\\a.py"]), "expected_files[0] must be a repository-relative"),
        (_set("expected_files", ["src/../a.py"]), "expected_files[0] must be a repository-rel"),
        (_set("expected_files", []), "expected_files must be empty for no_answer and non-empty"),
        (_set("expected_files", ["src/units.py"], 13), "must be empty for no_answer"),
        (_set("mode", "explain", 9), "query 'g10': kind code needs mode code"),
    ],
)
def test_every_rule_is_enforced_and_names_only_the_id_and_the_field(
    change: Callable[[dict[str, Any]], None], fragment: str
) -> None:
    with pytest.raises(GoldenQueriesError, match=None) as raised:
        _parse(_edit(change))

    assert fragment in str(raised.value)
    assert SENTINEL not in str(raised.value)


@pytest.mark.parametrize(
    ("data", "fragment"),
    [
        (b"\xff\xfe", "not UTF-8 JSON"),
        (b"{not json", "not UTF-8 JSON"),
        (b"[]", "must be an object"),
    ],
)
def test_undecodable_files_are_refused(data: bytes, fragment: str) -> None:
    with pytest.raises(GoldenQueriesError, match=fragment):
        parse_generation_golden(data, settings=SETTINGS)


def test_unknown_and_missing_keys_are_named_without_values() -> None:
    def change(document: dict[str, Any]) -> None:
        del document["queries"][0]["mode"]
        document["queries"][0]["answer"] = SENTINEL

    with pytest.raises(GoldenQueriesError) as raised:
        _parse(_edit(change))

    assert "unknown keys ['answer'], missing keys ['mode']" in str(raised.value)
    assert SENTINEL not in str(raised.value)


# --- quotas and the repository ------------------------------------------------------------------


def test_a_file_meeting_the_quotas_passes_and_reports_counts_only() -> None:
    lines, met = quota_report(_parse(_valid_document()))

    assert met
    assert lines[0] == "questions 24: dev 16, holdout 8"
    assert all(line.startswith("  [OK]") for line in lines[1:7])
    assert "  holdout  es    no_answer   1" in lines
    assert lines[-1] == "  modes: explain 19, code 5"
    assert SENTINEL not in "\n".join(lines)


def _move(index: int, **values: str) -> Callable[[dict[str, Any]], None]:
    def change(document: dict[str, Any]) -> None:
        document["queries"][index].update(values)
        if values.get("kind") == "explain":
            document["queries"][index].update(
                expect_abstention=False, expected_files=["src/units.py"], mode="explain"
            )

    return change


@pytest.mark.parametrize(
    ("change", "failed"),
    [
        (_move(12, kind="explain"), "no_answer >= 6"),  # a dev no_answer becomes explain
        (_move(0, split="holdout"), None),  # 9 holdout: still ceil(24/3) + 1
        (_move(23, kind="explain"), "holdout no_answer >= 2"),
        (_move(20, kind="explain", mode="explain"), "holdout covers every kind"),
    ],
)
def test_each_quota_can_fail(change: Callable[[dict[str, Any]], None], failed: str | None) -> None:
    document = _edit(change)
    if failed == "holdout covers every kind":
        document["queries"][21].update(kind="explain", mode="explain")

    lines, met = quota_report(_parse(document))

    assert met is (failed is None)
    if failed is not None:
        assert any(line.startswith("  [NO]") and failed in line for line in lines)


def test_the_holdout_size_bounds_are_ceil_n_over_3_plus_or_minus_one() -> None:
    document = _valid_document()
    for index in (0, 1):  # 10 holdout > ceil(24/3) + 1
        document["queries"][index]["split"] = "holdout"

    lines, met = quota_report(_parse(document))

    assert not met
    assert f"  [NO] holdout within {math.ceil(24 / 3) - 1}..{math.ceil(24 / 3) + 1}" in "\n".join(
        lines
    )


def test_both_languages_must_appear_in_both_splits() -> None:
    document = _valid_document()
    for query in document["queries"]:
        if query["split"] == "dev":
            query["lang"] = "en"

    lines, met = quota_report(_parse(document))

    assert not met
    assert any("[NO] dev covers both languages" in line for line in lines)


def test_repository_problems_name_the_head_and_the_missing_files() -> None:
    golden = _parse(_valid_document())

    assert repository_problems(golden, head=SHA, chunk_files={"src/units.py"}) == []
    problems = repository_problems(golden, head="d" * 40, chunk_files={"docs/guide.md"})
    assert problems[0] == "corpus_commit is not the repository's HEAD"
    assert "query 'g01': expected_files[0] have no chunks" in problems


# --- the CLI -------------------------------------------------------------------------------------


@pytest.fixture
def repo(tmp_path: Path) -> tuple[Path, Path]:
    root = tmp_path / "repo"
    for relative, text in FILES.items():
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        (root / relative).write_text(text, encoding="utf-8")
    (root / ".git").mkdir()
    (root / ".git" / "HEAD").write_text(SHA + "\n", encoding="ascii")
    rules = tmp_path / "rules"
    rules.write_text("", encoding="utf-8")
    return root, rules


def _run(
    repo: tuple[Path, Path], tmp_path: Path, document: object | None, *extra: str
) -> tuple[int, str]:
    root, rules = repo
    golden = tmp_path / "golden.json"
    if document is not None:
        golden.write_bytes(_bytes(document))
    out = StringIO()
    code = module.main(
        ["--golden", str(golden), "--repo", str(root), "--rules-file", str(rules), *extra],
        stdout=out,
    )
    return code, out.getvalue()


def test_check_only_prints_counts_and_the_sha256_only(
    repo: tuple[Path, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    document = _valid_document()

    code, text = _run(repo, tmp_path, document, "--check-only")

    assert code == 0
    assert "questions 24: dev 16, holdout 8" in text
    assert f"questions sha256 {module.golden_sha256(_bytes(document))}" in text
    assert text.endswith("RESULT: OK (valid; quotas met)\n")
    assert SENTINEL not in text + capsys.readouterr().err


@pytest.mark.parametrize(
    ("document", "extra", "fragment"),
    [
        (None, ("--check-only",), "cannot read the golden file (FileNotFoundError)"),
        (_valid_document(), (), "only --check-only is available here"),
        ({"version": 1}, ("--check-only",), "must be an object with keys"),
        (_edit(_top("corpus_commit", "d" * 40)), ("--check-only",), "does not match the repo"),
        (_edit(_set("expected_files", ["src/absent.py"])), ("--check-only",), "does not match"),
        (_edit(_move(12, kind="explain")), ("--check-only",), "misses a quota"),
    ],
)
def test_check_only_fails_with_exit_2_and_never_shows_text(
    repo: tuple[Path, Path],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    document: object | None,
    extra: tuple[str, ...],
    fragment: str,
) -> None:
    code, text = _run(repo, tmp_path, document, *extra)

    assert code == 2
    assert fragment in text
    assert text.endswith("RESULT: FAIL (exit 2 USAGE)\n")
    assert SENTINEL not in text + capsys.readouterr().err


def test_a_repository_without_head_is_an_ingestion_failure(
    repo: tuple[Path, Path], tmp_path: Path
) -> None:
    (repo[0] / ".git" / "HEAD").unlink()

    code, text = _run(repo, tmp_path, _valid_document(), "--check-only")

    assert code == 20
    assert "RESULT: FAIL (exit 20 INGESTION)" in text


def test_logs_carry_metadata_only(
    repo: tuple[Path, Path], tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)

    _run(repo, tmp_path, _valid_document(), "--check-only")
    _run(repo, tmp_path, _edit(_set("query", "TODO " + SENTINEL)), "--check-only")

    records = [r for r in caplog.records if r.name == module.__name__]
    assert [r.getMessage() for r in records] == [
        "generation_golden.checked",
        "generation_golden.failed",
    ]
    assert SENTINEL not in caplog.text
    assert all(SENTINEL not in json.dumps(r.__dict__, default=str) for r in caplog.records)

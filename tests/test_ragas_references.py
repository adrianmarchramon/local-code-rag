"""Phase 7, B1: the owner's RAGAS references, strict and content-free (synthetic data only)."""

from __future__ import annotations

import copy
import hashlib
import json
from io import StringIO
from pathlib import Path
from typing import Any

import pytest

from src.errors import ReferencesError
from src.evaluation import ragas_eval
from src.evaluation.generation_golden import GenerationGolden, parse_generation_golden
from src.evaluation.ragas_references import (
    FORMAT,
    MAX_SENTENCE_CHARS,
    MAX_SENTENCES,
    bind_references,
    check_lines,
    eligible_questions,
    missing_ids,
    parse_references,
    reference_text,
)
from src.generation.types import GenerationSettings

ROOT = Path(__file__).resolve().parents[1]
GOLDEN_EXAMPLE = ROOT / "eval" / "generation_golden.example.json"
REFERENCES_EXAMPLE = ROOT / "eval" / "ragas_references.example.json"
SENTINEL = "SENTINEL_refs_7c1"


def _golden() -> GenerationGolden:
    return parse_generation_golden(
        GOLDEN_EXAMPLE.read_bytes(), settings=GenerationSettings.from_config()
    )


def _document(**changes: Any) -> dict[str, Any]:
    document = {
        "format": FORMAT,
        "version": 1,
        "golden_sha256": _golden().sha256,
        "references": [
            {"id": "gen-ex-01", "sentences": ["One fact.", "Another fact."]},
            {"id": "gen-ex-02", "sentences": ["Un hecho."]},
        ],
    }
    document.update(changes)
    return document


def _bytes(document: object) -> bytes:
    return json.dumps(document).encode("utf-8")


def _entry(sentences: object, ident: str = "gen-ex-01") -> dict[str, Any]:
    return _document(references=[{"id": ident, "sentences": sentences}])


def test_the_versioned_example_is_valid_and_complete() -> None:
    golden = _golden()
    references = parse_references(REFERENCES_EXAMPLE.read_bytes())

    bound = bind_references(references, golden)
    lines, ok = check_lines(references, golden)

    assert ok
    assert sorted(bound) == ["gen-ex-01", "gen-ex-02"]
    assert [q.id for q in eligible_questions(golden)] == ["gen-ex-01", "gen-ex-02"]
    assert lines[-1] == "RESULT: OK (complete)"


def test_only_answerable_explain_and_identifier_questions_are_eligible() -> None:
    golden = _golden()

    kinds = {q.id: q.kind for q in golden.questions}
    eligible = {q.id for q in eligible_questions(golden)}

    assert kinds == {
        "gen-ex-01": "explain",
        "gen-ex-02": "identifier",
        "gen-ex-03": "code",
        "gen-ex-04": "no_answer",
    }
    assert eligible == {"gen-ex-01", "gen-ex-02"}


def test_sentences_join_with_one_space_in_order() -> None:
    references = parse_references(_bytes(_document()))

    assert references.by_id()["gen-ex-01"].text == "One fact. Another fact."
    assert reference_text(("a.", "b.", "c.")) == "a. b. c."


@pytest.mark.parametrize(
    ("document", "fragment"),
    [
        (_document(format="other/format"), "format must be"),
        (_document(version=2), "version must be 1"),
        (_document(version=True), "version must be 1"),
        (_document(golden_sha256="ABC"), "golden_sha256 must be"),
        (_document(golden_sha256="0" * 63), "golden_sha256 must be"),
        ({**_document(), "extra": 1}, "must be an object with keys"),
        (_document(references=[]), "references must be a non-empty list"),
        (_document(references=["x"]), "reference #1: must be an object"),
        (_document(references=[{"id": "gen-ex-01"}]), "missing keys ['sentences']"),
        (
            _document(references=[{"id": "gen-ex-01", "sentences": ["a."], "note": "x"}]),
            "unknown keys ['note']",
        ),
        (_document(references=[{"id": "bad id!", "sentences": ["a."]}]), "id must match"),
        (
            _document(
                references=[
                    {"id": "gen-ex-01", "sentences": ["a."]},
                    {"id": "gen-ex-01", "sentences": ["b."]},
                ]
            ),
            "id is repeated",
        ),
        (_entry([]), "sentences must be a non-empty list"),
        (_entry("one string"), "sentences must be a non-empty list"),
        (_entry(["a."] * 2), "repeats an earlier sentence"),
        (_entry([f"s{i}." for i in range(MAX_SENTENCES + 1)]), "more than"),
        (_entry([1]), "must be a non-empty string"),
        (_entry(["   "]), "must be a non-empty string"),
        (_entry(["TODO write this"]), "placeholder"),
        (_entry(["<reference>"]), "placeholder"),
    ],
)
def test_malformed_files_are_refused_with_id_and_field_only(
    document: object, fragment: str
) -> None:
    with pytest.raises(ReferencesError, match=fragment.replace("[", r"\[").replace("]", r"\]")):
        parse_references(_bytes(document))


@pytest.mark.parametrize(
    ("sentence", "fragment"),
    [
        (f"{SENTINEL} " + "x" * MAX_SENTENCE_CHARS, "longer than"),
        (f"{SENTINEL} first.\nsecond.", "one line without control characters"),
        (f"{SENTINEL}\tcolumn.", "one line without control characters"),
        (f"{SENTINEL} a.\u2028b.", "one line without control characters"),
        (f"{SENTINEL}\x00.", "one line without control characters"),
        (f" {SENTINEL} padded.", "leading or trailing whitespace"),
    ],
)
def test_errors_never_carry_the_text(sentence: str, fragment: str) -> None:
    with pytest.raises(ReferencesError) as caught:
        parse_references(_bytes(_entry([sentence])))

    error = caught.value
    assert fragment in str(error)
    assert "gen-ex-01" in str(error)  # the ID and the field, never the value
    for shown in (str(error), repr(error), str(error.__cause__), str(error.__context__)):
        assert SENTINEL not in shown


@pytest.mark.parametrize(
    "data",
    [b"{not json", b"\xff\xfe\x00", json.dumps(SENTINEL).encode(), b"[]"],
)
def test_undecodable_or_non_object_files_are_refused_without_their_bytes(data: bytes) -> None:
    with pytest.raises(ReferencesError) as caught:
        parse_references(data)

    assert SENTINEL not in str(caught.value)
    assert caught.value.__cause__ is None


def test_a_reference_never_shows_its_sentences_in_a_repr() -> None:
    references = parse_references(_bytes(_entry([f"{SENTINEL} fact."])))

    assert SENTINEL not in repr(references)
    assert SENTINEL not in repr(references.entries[0])


def test_binding_checks_the_golden_sha256_and_eligibility() -> None:
    golden = _golden()

    with pytest.raises(ReferencesError, match="another version of the questions"):
        bind_references(parse_references(_bytes(_document(golden_sha256="0" * 64))), golden)
    with pytest.raises(ReferencesError, match="'gen-ex-99': id is not in the golden file"):
        bind_references(parse_references(_bytes(_entry(["a."], "gen-ex-99"))), golden)
    for ineligible in ("gen-ex-03", "gen-ex-04"):  # code and no_answer
        with pytest.raises(ReferencesError, match="not an answerable explain/identifier"):
            bind_references(parse_references(_bytes(_entry(["a."], ineligible))), golden)


def test_a_partial_file_is_valid_and_reports_the_missing_ids() -> None:
    golden = _golden()
    references = parse_references(_bytes(_entry([f"{SENTINEL} fact."])))

    bound = bind_references(references, golden)
    lines, ok = check_lines(references, golden)
    report = "\n".join(lines)

    assert ok
    assert missing_ids(bound, golden) == ["gen-ex-02"]
    assert "missing IDs (1): gen-ex-02" in report
    assert "references 1 of 2 eligible questions" in report
    assert report.endswith("RESULT: OK (partial: 1 eligible questions have no reference yet)")
    assert SENTINEL not in report


def test_a_golden_mismatch_fails_the_check_without_details() -> None:
    references = parse_references(_bytes(_document(golden_sha256="0" * 64)))

    lines, ok = check_lines(references, _golden())

    assert not ok
    assert lines == [
        "golden_sha256 matches the golden file: no",
        "RESULT: FAIL (the references were written for another golden file)",
    ]


def _write(tmp_path: Path, document: object) -> Path:
    path = tmp_path / "refs.json"
    path.write_bytes(_bytes(document))
    return path


def test_the_cli_check_prints_counts_only(tmp_path: Path) -> None:
    document = copy.deepcopy(_document())
    document["references"][0]["sentences"] = [f"{SENTINEL} one.", f"{SENTINEL} two."]
    out = StringIO()

    code = ragas_eval.main(
        ["check", "--golden", str(GOLDEN_EXAMPLE), "--references", str(_write(tmp_path, document))],
        stdout=out,
    )

    text = out.getvalue()
    assert code == 0
    assert SENTINEL not in text
    assert "golden_sha256 matches the golden file: yes" in text
    expected_sha = hashlib.sha256(_bytes(document)).hexdigest()
    assert f"references sha256 {expected_sha}" in text
    assert "sentences per reference: min 1, median 1.5, max 2" in text


@pytest.mark.parametrize(
    "document",
    [_document(version=9), _document(golden_sha256="0" * 64), _entry(["a."], "gen-ex-04")],
)
def test_the_cli_check_fails_with_exit_2(tmp_path: Path, document: object) -> None:
    out = StringIO()

    code = ragas_eval.main(
        ["check", "--golden", str(GOLDEN_EXAMPLE), "--references", str(_write(tmp_path, document))],
        stdout=out,
    )

    assert code == 2
    assert "RESULT: FAIL (" in out.getvalue()


def test_the_cli_check_reports_an_unreadable_file_without_its_path(tmp_path: Path) -> None:
    out = StringIO()
    missing = tmp_path / f"{SENTINEL}.json"

    code = ragas_eval.main(
        ["check", "--golden", str(GOLDEN_EXAMPLE), "--references", str(missing)], stdout=out
    )

    assert code == 2
    assert "cannot read the references file (FileNotFoundError)" in out.getvalue()
    assert SENTINEL not in out.getvalue()

"""Phase 5 (owner's D12): the format of the owner's generation questions (P10), on the
versioned synthetic example only. The owner's real file stays local and git-ignored; this
module never opens it. No evaluation code here: Step 8 loads and scores the questions.

Format (``version`` 1, ``format`` ``local-code-rag/generation-golden``): ``corpus_commit``
(the 40-hex SHA the questions were written against) and ``queries``, each with ``id``,
``split`` (``dev``/``holdout``), ``lang`` (``en``/``es``), ``kind`` (``explain``,
``identifier``, ``code``, ``no_answer``), ``mode`` (``explain``/``code``), ``query``,
``expect_abstention`` and ``expected_files``, plus an optional ``notes``. Rules: ``kind``
``code`` uses ``mode`` ``code``; ``expect_abstention`` is true exactly for ``no_answer``,
which lists no expected files; every other kind lists at least one.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pathspec

from src.generation.types import AnswerMode

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "eval" / "generation_golden.example.json"
REQUIRED = frozenset(
    {"id", "split", "lang", "kind", "mode", "query", "expect_abstention", "expected_files"}
)
OPTIONAL = frozenset({"notes"})
KINDS = frozenset({"explain", "identifier", "code", "no_answer"})
ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")


def _example() -> dict[str, Any]:
    document: dict[str, Any] = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    return document


def test_the_real_questions_are_git_ignored_and_the_example_is_not() -> None:
    lines = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    spec = pathspec.GitIgnoreSpec.from_lines(lines)

    assert spec.match_file("eval/generation_golden.json")
    assert spec.match_file("eval/generation_golden_v2.json")
    assert not spec.match_file("eval/generation_golden.example.json")


def test_the_example_follows_the_documented_format() -> None:
    document = _example()

    assert set(document) == {"version", "format", "corpus_commit", "queries"}
    assert document["version"] == 1
    assert document["format"] == "local-code-rag/generation-golden"
    assert re.fullmatch(r"[0-9a-f]{40}", document["corpus_commit"])
    ids = [q["id"] for q in document["queries"]]
    assert len(ids) == len(set(ids))
    for query in document["queries"]:
        assert REQUIRED <= set(query) <= REQUIRED | OPTIONAL
        assert ID_RE.fullmatch(query["id"])
        assert query["split"] in {"dev", "holdout"}
        assert query["lang"] in {"en", "es"}
        assert query["kind"] in KINDS
        assert query["mode"] in {m.value for m in AnswerMode}
        assert isinstance(query["query"], str)
        assert query["query"].strip()
        assert query["expect_abstention"] is (query["kind"] == "no_answer")
        assert all(isinstance(f, str) and f for f in query["expected_files"])
        assert bool(query["expected_files"]) is (query["kind"] != "no_answer")
        if query["kind"] == "code":
            assert query["mode"] == "code"


def test_the_example_covers_every_kind_split_and_language() -> None:
    queries = _example()["queries"]

    assert {q["kind"] for q in queries} == KINDS
    assert {q["split"] for q in queries} == {"dev", "holdout"}
    assert {q["lang"] for q in queries} == {"en", "es"}

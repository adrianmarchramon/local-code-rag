"""Phase 4, Step 1: golden v2 (chunk-level answers, splits), its metrics, quotas and CLI.

Synthetic repositories and queries only. v1 behaviour is covered, unchanged, by
``tests/test_retrieval_eval.py``; here v1 only appears to prove it still parses the same.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from io import StringIO
from pathlib import Path

import pytest
from fake_embedding import FakeEmbedding

from src import config
from src.errors import GoldenQueriesError
from src.evaluation import retrieval as ev
from src.evaluation.relevance import RELEVANCE_RULE, Answer
from src.evaluation.retrieval import (
    FileCatalog,
    GoldenQuery,
    RankedChunk,
    baseline_record_v2,
    catalog_from_nodes,
    evaluate,
    load_golden,
    parse_golden,
    parse_golden_v2,
    quota_report,
    render,
    without_holdout_ranks,
)
from src.indexing import loading
from src.indexing.build_index import build_index_with_report
from src.indexing.manifest import IndexManifest
from src.ingestion.chunker import chunk_documents
from src.ingestion.loader import load_repository

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_V2 = REPO_ROOT / "eval" / "retrieval_golden_v2.example.json"
EXAMPLE_V1 = REPO_ROOT / "eval" / "retrieval_golden.example.json"
SECRET = "SENTINEL_GOLDEN_V2_TEXT_7c41"  # noqa: S105 (a sentinel, not a password)
FILES = {
    "src/auth.py": 'def verify_token(t):\n    return t == "ok"\n\n\nMAX_RETRIES = 3\n',
    "src/rows.py": "def read_rows(path):\n    return []\n",
    "docs/rows.md": "# Rows\n\nRows are read by read_rows.\n",
}


def _write_repo(root: Path) -> Path:
    for relative, text in FILES.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return root


@pytest.fixture
def repo(tmp_path: Path) -> tuple[Path, Path]:
    rules = tmp_path / "rules"
    rules.write_text("", encoding="utf-8")
    return _write_repo(tmp_path / "repo"), rules


@pytest.fixture
def catalog(repo: tuple[Path, Path]) -> dict[str, FileCatalog]:
    root, rules = repo
    return catalog_from_nodes(chunk_documents(load_repository(root, rules_file=rules)))


def _golden(queries: list[dict[str, object]], version: int = 2) -> bytes:
    return json.dumps({"version": version, "queries": queries}).encode("utf-8")


def _query(qid: str = "q1", **changes: object) -> dict[str, object]:
    base: dict[str, object] = {
        "id": qid,
        "intent": f"intent-{qid}",
        "lang": "en",
        "kind": "concept",
        "query": f"{SECRET} how is it done?",
        "expected_files": ["src/auth.py"],
        "answers": [{"file": "src/auth.py", "start_line": 1, "end_line": 2}],
        "split": "dev",
    }
    base.update(changes)
    return base


# --- the strict v2 loader ----------------------------------------------------------------------


def test_the_versioned_v2_example_is_valid_against_its_synthetic_repository(
    catalog: dict[str, FileCatalog],
) -> None:
    queries = parse_golden_v2(EXAMPLE_V2.read_bytes(), catalog=catalog)

    assert [q.id for q in queries] == ["ex01", "ex02", "ex03", "ex04"]
    assert [q.split for q in queries] == ["dev", "dev", "holdout", "holdout"]
    assert queries[3].answers == (Answer("src/auth.py", 5, 5),)
    assert queries[3].detail == "casing"
    assert queries[0].detail is None


def test_v1_still_parses_exactly_as_before_and_v1_parser_still_refuses_v2() -> None:
    data = EXAMPLE_V1.read_bytes()

    assert load_golden(data) == (1, parse_golden(data))
    assert all(q.answers == () and q.split == "dev" for q in parse_golden(data))
    with pytest.raises(GoldenQueriesError, match="version must be 1"):
        parse_golden(EXAMPLE_V2.read_bytes())
    with pytest.raises(GoldenQueriesError, match=r"version must be one of \[1, 2\]"):
        load_golden(_golden([_query()], version=3))


@pytest.mark.parametrize(
    ("query", "match"),
    [
        (_query(answers=[]), "q1': answers must be a non-empty list"),
        ({k: v for k, v in _query().items() if k != "split"}, r"missing keys \['split'\]"),
        (_query(split="test"), "split must be one of"),
        (_query(detail="usage"), "detail is only for identifier queries"),
        (_query(kind="identifier", detail="other"), "detail must be one of"),
        (_query(answers=[{"file": "src/auth.py", "start_line": 1}]), r"answers\[0\] must be"),
        (
            _query(answers=[{"file": "src/rows.py", "start_line": 1, "end_line": 2}]),
            r"answers\[0\]\.file must be one of the query's expected_files",
        ),
        (
            _query(answers=[{"file": "src/auth.py", "start_line": 3, "end_line": 2}]),
            r"answers\[0\]: lines must be integers",
        ),
        (
            _query(answers=[{"file": "src/auth.py", "start_line": True, "end_line": 2}]),
            r"answers\[0\]: lines must be integers",
        ),
        (
            _query(
                answers=[
                    {"file": "src/auth.py", "start_line": 1, "end_line": 2},
                    {"file": "src/auth.py", "start_line": 1, "end_line": 2},
                ]
            ),
            r"answers\[1\] is repeated",
        ),
    ],
    ids=[
        "empty",
        "no_split",
        "split",
        "detail_concept",
        "detail",
        "answer_keys",
        "answer_file",
        "order",
        "bool",
        "repeat",
    ],
)
def test_every_v2_error_names_the_query_and_field_never_its_text(
    query: dict[str, object], match: str
) -> None:
    with pytest.raises(GoldenQueriesError, match=match) as raised:
        parse_golden_v2(_golden([query]))

    assert SECRET not in str(raised.value)


def test_answers_are_checked_against_the_indexed_lines_and_chunks(
    catalog: dict[str, FileCatalog],
) -> None:
    beyond = _golden([_query(answers=[{"file": "src/auth.py", "start_line": 4, "end_line": 9}])])
    with pytest.raises(GoldenQueriesError, match=r"answers\[0\]\.end_line is beyond the file's"):
        parse_golden_v2(beyond, catalog=catalog)

    # Lines 3-4 of auth.py are blank: no chunk covers half of them, nor they half of a chunk.
    blank = _golden([_query(answers=[{"file": "src/auth.py", "start_line": 3, "end_line": 4}])])
    with pytest.raises(GoldenQueriesError, match="makes no indexed chunk relevant"):
        parse_golden_v2(blank, catalog=catalog)

    unknown = _golden([_query(expected_files=["src/missing.py"])])
    with pytest.raises(GoldenQueriesError, match="are not files in the index"):
        parse_golden_v2(unknown, catalog=catalog)


def test_queries_that_share_an_intent_must_share_a_split() -> None:
    data = _golden(
        [_query("q1", intent="pair"), _query("q2", intent="pair", lang="es", split="holdout")]
    )

    with pytest.raises(GoldenQueriesError, match=r"queries \['q1', 'q2'\]: .* share a split"):
        parse_golden_v2(data)


# --- evaluation, records and rendering ---------------------------------------------------------


class _Scripted:
    def __init__(self, rankings: dict[str, list[tuple[str, int, int]]]) -> None:
        self._rankings = rankings

    @property
    def name(self) -> str:
        return "scripted"

    def rank(self, query: str, depth: int) -> Sequence[RankedChunk]:
        return [
            RankedChunk(f, s, e, None, f"n{i}", 0.5, "code")
            for i, (f, s, e) in enumerate(self._rankings[query][:depth])
        ]


def _queries() -> tuple[GoldenQuery, ...]:
    auth = (Answer("src/auth.py", 10, 20),)
    return (
        GoldenQuery("d1", "i1", "en", "concept", f"{SECRET} 1", ("src/auth.py",), auth, "dev"),
        GoldenQuery(
            "h1",
            "i2",
            "es",
            "identifier",
            f"{SECRET} 2",
            ("src/auth.py",),
            auth,
            "holdout",
            "usage",
        ),
    )


def _evaluated() -> ev.EvaluationResult:
    retriever = _Scripted(
        {
            # d1: the right file at rank 1, but its heading chunk; the answer at rank 2.
            f"{SECRET} 1": [("src/auth.py", 1, 3), ("src/auth.py", 10, 20)],
            # h1: the answer never comes.
            f"{SECRET} 2": [("src/rows.py", 1, 2), ("src/auth.py", 1, 3)],
        }
    )
    return evaluate(_queries(), retriever, {"src/auth.py": "python", "src/rows.py": "python"})


def test_chunk_metrics_see_what_file_metrics_cannot() -> None:
    result = _evaluated()

    assert result.ranks() == {"d1": 1, "h1": 2}
    assert result.chunk_ranks() == {"d1": 2, "h1": None}
    assert result.metrics["hit@1"] == 0.5
    assert result.chunk_metrics is not None
    assert result.chunk_metrics["chunk_hit@1"] == 0.0
    assert result.chunk_metrics["candidate_recall"] == 0.5
    assert result.chunk_breakdown is not None
    assert set(result.chunk_breakdown) == {"lang", "kind", "target", "split", "detail"}
    assert result.chunk_breakdown["split"]["holdout"]["chunk_hit@5"] == 0.0
    assert result.chunk_breakdown["detail"]["usage"]["n"] == 1


def test_v1_queries_get_no_chunk_metrics() -> None:
    queries = tuple(
        GoldenQuery(q.id, q.intent, q.lang, q.kind, q.query, q.expected_files) for q in _queries()
    )
    result = evaluate(queries, _Scripted({q.query: [("src/auth.py", 1, 3)] for q in queries}), {})

    assert result.chunk_metrics is None
    assert result.chunk_breakdown is None
    assert "chunk" not in render(result)


def test_rendering_never_shows_holdout_ranks() -> None:
    text = render(_evaluated())

    assert "d1=1/2" in text
    assert "h1=" not in text
    assert "holdout: 1 queries; per-query ranks are not shown" in text
    assert SECRET not in text


def _manifest(tmp_path: Path) -> IndexManifest:
    root = tmp_path / "repo"
    _write_repo(root)
    rules = tmp_path / "rules"
    rules.write_text("", encoding="utf-8")
    from src.indexing.vector_store import ChromaIndexStore

    store = ChromaIndexStore(tmp_path / "vs", "code")
    build_index_with_report(root, store, FakeEmbedding(), rules_file=rules)
    manifest = store.read_manifest()
    assert manifest is not None
    return manifest


def test_the_v2_baseline_has_no_text_paths_or_lines_and_hides_nothing_on_disk(
    tmp_path: Path,
) -> None:
    record = baseline_record_v2(_evaluated(), "f" * 64, _manifest(tmp_path))
    text = json.dumps(record)

    assert record["version"] == 2
    assert record["relevance_rule"] == RELEVANCE_RULE
    assert record["queries"] == {
        "sha256": "f" * 64,
        "count": 2,
        "by_split": {"dev": 1, "holdout": 1},
    }
    assert record["ranks"] == {
        "d1": {"split": "dev", "file": 1, "chunk": 2},
        "h1": {"split": "holdout", "file": 2, "chunk": None},
    }
    metrics = record["metrics"]
    assert isinstance(metrics, dict)
    assert set(metrics) == {"all", "dev", "holdout"}
    for forbidden in (SECRET, "src/auth.py", "start_line", "end_line"):
        assert forbidden not in text
    shown = without_holdout_ranks(record)
    assert shown["ranks"] == {"d1": {"split": "dev", "file": 1, "chunk": 2}}
    assert shown["holdout_ranks_hidden"] == 1


# --- quotas ------------------------------------------------------------------------------------


def _many(count: int, *, holdout: int, identifiers: int, spanish: int) -> tuple[GoldenQuery, ...]:
    out = []
    for i in range(count):
        out.append(
            GoldenQuery(
                f"n{i:02d}",
                f"i{i}",
                "es" if i < spanish else "en",
                "identifier" if i % 3 == 0 and i // 3 < identifiers else "concept",
                f"{SECRET} {i}",
                ("src/auth.py",),
                (Answer("src/auth.py", 1, 2),),
                "holdout" if i >= count - holdout else "dev",
            )
        )
    return tuple(out)


def test_the_quota_report_counts_and_never_prints_text() -> None:
    v1 = GoldenQuery("q01_en", "x", "en", "concept", f"{SECRET} v1", ("src/auth.py",), (), "dev")
    queries = (v1, *_many(42, holdout=21, identifiers=14, spanish=14))

    lines, met = quota_report(queries, v1_ids={"q01_en"})

    text = "\n".join(lines)
    assert met
    assert "queries 43: 1 copied from v1, 42 new" in text
    assert "[OK] new holdout queries >= 20: 21" in text
    assert "  holdout  en    concept     " in text  # the columns never run together
    assert "  dev      es    identifier  " in text
    assert SECRET not in text
    assert "src/auth.py" not in text


def test_missed_quotas_and_thin_holdouts_are_reported() -> None:
    lines, met = quota_report(_many(10, holdout=2, identifiers=1, spanish=0), v1_ids=set())

    text = "\n".join(lines)
    assert not met
    assert "[NO] new queries >= 40: 10" in text
    assert "[NO] ES >= 1/3 of the new: 0" in text
    assert "WARNING: the holdout does not cover both languages" in text


# --- CLI ---------------------------------------------------------------------------------------


@pytest.fixture
def indexed(
    tmp_path: Path, repo: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, Path]:
    root, rules = repo
    from src.indexing.vector_store import ChromaIndexStore

    build_index_with_report(
        root, ChromaIndexStore(tmp_path / "vs", "code"), FakeEmbedding(), rules_file=rules
    )
    monkeypatch.setattr(config, "VECTOR_STORE_DIR", tmp_path / "vs")
    monkeypatch.setattr(loading, "get_embedding_model", FakeEmbedding)
    return root, rules


def _run(argv: list[str]) -> tuple[int, str]:
    out = StringIO()
    return ev.main(argv, stdout=out), out.getvalue()


def test_check_only_validates_counts_and_needs_no_index(
    repo: tuple[Path, Path], tmp_path: Path
) -> None:
    root, rules = repo
    golden = tmp_path / "g.json"
    golden.write_bytes(EXAMPLE_V2.read_bytes())
    base = ["--golden", str(golden), "--repo", str(root), "--rules-file", str(rules)]

    code, output = _run([*base, "--check-only", "--v1-golden", str(tmp_path / "absent.json")])

    assert code == 2  # 4 queries miss the quotas, but the file itself is valid
    assert "queries 4: 0 copied from v1, 4 new" in output
    assert "the golden file misses a quota" in output
    assert "access token" not in output
    assert "read_rows" not in output
    v1 = tmp_path / "v1.json"
    v1.write_bytes(EXAMPLE_V1.read_bytes())
    code_v1, output_v1 = _run(
        ["--golden", str(v1), "--repo", str(root), "--rules-file", str(rules), "--check-only"]
    )
    assert code_v1 == 2
    assert "needs a version 2 golden file" in output_v1


def test_the_cli_measures_a_split_and_writes_a_reproducible_v2_baseline(
    indexed: tuple[Path, Path], tmp_path: Path
) -> None:
    root, rules = indexed
    golden = tmp_path / "g.json"
    golden.write_bytes(EXAMPLE_V2.read_bytes())
    base = ["--golden", str(golden), "--repo", str(root), "--rules-file", str(rules)]

    code_dev, dev = _run(base)
    first, second = tmp_path / "b1.json", tmp_path / "b2.json"
    code_all, everything = _run([*base, "--split", "all", "--write-baseline", str(first)])
    _run([*base, "--split", "all", "--write-baseline", str(second)])
    code_json, as_json = _run([*base, "--split", "all", "--json"])

    assert (code_dev, code_all, code_json) == (0, 0, 0)
    assert "3 queries" not in dev
    assert "2 queries" in dev
    assert "ex03=" not in everything
    assert "ex04=" not in everything
    assert "holdout: 2 queries" in everything
    assert json.loads(as_json)["holdout_ranks_hidden"] == 2
    assert "ex03" not in as_json
    one, two = (json.loads(p.read_text(encoding="utf-8")) for p in (first, second))
    one.pop("created_utc")
    two.pop("created_utc")
    assert one == two
    assert set(one["ranks"]) == {"ex01", "ex02", "ex03", "ex04"}
    assert one["queries"]["by_split"] == {"dev": 2, "holdout": 2}


def test_the_cli_refuses_an_empty_split(indexed: tuple[Path, Path], tmp_path: Path) -> None:
    root, rules = indexed
    v1 = tmp_path / "v1.json"
    v1.write_bytes(
        json.dumps(
            {
                "version": 1,
                "queries": [
                    {
                        "id": "x1",
                        "intent": "i",
                        "lang": "en",
                        "kind": "concept",
                        "query": "verify token",
                        "expected_files": ["src/auth.py"],
                    }
                ],
            }
        ).encode()
    )

    code, output = _run(
        ["--golden", str(v1), "--repo", str(root), "--rules-file", str(rules), "--split", "holdout"]
    )

    assert code == 2
    assert "no queries in split 'holdout'" in output

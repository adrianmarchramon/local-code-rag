"""Phase 4, Step 7: the F4-P2 key test machinery (hermetic; synthetic golden and repository).

The verdict is computed from ranks alone, so its rules are checked on hand-made ranks; the
CLI runs on the versioned synthetic golden v2 example (ex03/ex04 are its holdout), whose
IDs must never reach the output or the verdict file.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from io import StringIO
from pathlib import Path

import pytest
from fake_embedding import FakeEmbedding
from fake_reranker import FakeReranker

from src import config
from src.evaluation import key_test
from src.evaluation import retrieval as ev
from src.evaluation.key_test import check_frozen, code_hashes, freeze_record, judge
from src.indexing import loading
from src.indexing.build_index import build_index_with_report
from src.indexing.vector_store import ChromaIndexStore
from src.retrieval import retriever as retriever_module
from src.retrieval.retriever import RerankerSlot

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_V2 = REPO_ROOT / "eval" / "retrieval_golden_v2.example.json"
FILES = {
    "src/auth.py": 'def verify_token(t):\n    return t == "ok"\n\n\nMAX_RETRIES = 3\n',
    "src/rows.py": "def read_rows(path):\n    return []\n",
    "docs/rows.md": "# Rows\n\nRows are read by read_rows.\n",
}
HOLDOUT = ("h1", "h2", "h3", "h4")
BASE = {
    "d1": ("dev", 1),
    "d2": ("dev", 3),
    "h1": ("holdout", 1),
    "h2": ("holdout", 2),
    "h3": ("holdout", 7),
    "h4": ("holdout", None),
}
IDS = frozenset({"d1"})
SPANISH = frozenset({"h2", "h4"})


def _candidate(**changes: int | None) -> dict[str, int | None]:
    ranks = {query_id: rank for query_id, (_, rank) in BASE.items()}
    ranks.update(changes)
    return ranks


def test_no_regression_and_a_better_holdout_passes() -> None:
    verdict = judge(BASE, _candidate(h3=4), IDS, SPANISH)

    assert verdict["passed"] is True
    assert verdict["holdout_strictly_better_on_one"] is True


def test_one_regression_anywhere_fails_and_dev_ones_are_named() -> None:
    dev = judge(BASE, _candidate(h3=4, d2=6), IDS, SPANISH)
    holdout = judge(BASE, _candidate(h3=4, h1=2, h2=1), frozenset(), SPANISH)

    assert dev["passed"] is False
    assert dev["regressions"] == {"total": 1, "dev": 1, "dev_ids": ["d2"], "holdout": 0}
    holdout_regressions = holdout["regressions"]
    assert isinstance(holdout_regressions, dict)
    assert holdout_regressions["holdout"] == 0  # #1 lost by a concept is not a regression
    identifier = judge(BASE, _candidate(h3=4, d1=2), IDS, SPANISH)["regressions"]
    assert isinstance(identifier, dict)
    assert identifier["dev_ids"] == ["d1"]


def test_equal_or_worse_holdout_fails() -> None:
    same = judge(BASE, _candidate(), IDS, SPANISH)
    worse_mrr = judge(BASE, _candidate(h2=3), IDS, SPANISH)  # MRR@5 0.375 -> 0.333

    assert same["passed"] is False  # the vector baseline cannot pass against itself
    assert same["holdout_strictly_better_on_one"] is False
    assert worse_mrr["holdout_mrr5_ge"] is False
    assert worse_mrr["passed"] is False


def test_the_verdict_names_no_holdout_query() -> None:
    text = json.dumps(judge(BASE, _candidate(h3=4, h1=9), IDS, SPANISH))

    for query_id in HOLDOUT:
        assert query_id not in text
    assert '"holdout_es"' in text


def test_the_freeze_covers_settings_code_baseline_and_golden(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    baseline = tmp_path / "baseline.json"
    baseline.write_text("{}", encoding="utf-8")
    golden = EXAMPLE_V2.read_bytes()
    frozen = freeze_record(baseline, EXAMPLE_V2)

    assert all(check_frozen(frozen, baseline, golden).values())
    assert "retriever.py" in code_hashes()
    monkeypatch.setattr(config, "RRF_K", 61)
    assert check_frozen(frozen, baseline, golden)["settings_are_frozen"] is False
    monkeypatch.undo()
    baseline.write_text('{"edited": true}', encoding="utf-8")
    assert check_frozen(frozen, baseline, golden)["baseline_is_frozen"] is False
    assert check_frozen(frozen, baseline, b"{}")["golden_is_frozen"] is False


@pytest.fixture
def indexed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[Path, Path]]:
    root = tmp_path / "repo"
    for relative, text in FILES.items():
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        (root / relative).write_text(text, encoding="utf-8")
    rules = tmp_path / "rules"
    rules.write_text("", encoding="utf-8")
    build_index_with_report(
        root, ChromaIndexStore(tmp_path / "vs", "code"), FakeEmbedding(), rules_file=rules
    )
    monkeypatch.setattr(config, "VECTOR_STORE_DIR", tmp_path / "vs")
    monkeypatch.setattr(loading, "get_embedding_model", FakeEmbedding)
    monkeypatch.setattr(retriever_module, "PROCESS_RERANKER", RerankerSlot(FakeReranker))
    retriever_module.reset()
    yield root, rules
    retriever_module.reset()


def _key(argv: list[str]) -> tuple[int, str]:
    out = StringIO()
    return key_test.main(argv, stdout=out), out.getvalue()


def test_the_cli_judges_only_the_frozen_configuration_and_never_shows_the_holdout(
    indexed: tuple[Path, Path], tmp_path: Path
) -> None:
    root, rules = indexed
    common = ["--repo", str(root), "--rules-file", str(rules)]
    baseline = tmp_path / "baseline.json"
    code = ev.main(
        ["--golden", str(EXAMPLE_V2), *common, "--split", "all", "--write-baseline", str(baseline)],
        stdout=StringIO(),
    )
    assert code == 0
    paths = ["--golden", str(EXAMPLE_V2), "--baseline", str(baseline)]
    frozen, verdict = tmp_path / "frozen.json", tmp_path / "verdict.json"

    missing, _ = _key([*paths, "--frozen", str(frozen), *common])
    froze, _ = _key([*paths, "--frozen", str(frozen), "--freeze"])
    code, output = _key([*paths, "--frozen", str(frozen), "--out", str(verdict), *common])
    again, _ = _key([*paths, "--frozen", str(frozen), "--out", str(verdict), *common])

    assert missing == 13  # no frozen record: fails, never skips
    assert froze == 0
    assert code == 1  # the vector default against the vector baseline: not strictly better
    assert "F4-P2 not met" in output
    assert again == 2  # the verdict is never overwritten silently
    record = verdict.read_text(encoding="utf-8")
    for query_id in ("ex03", "ex04"):
        assert query_id not in output
        assert query_id not in record
    body = json.loads(record)
    assert body["mode"] == "vector"
    assert body["verdict"]["no_regressions"] is True
    assert body["verdict"]["passed"] is False
    baseline.write_text(baseline.read_text(encoding="utf-8") + " ", encoding="utf-8")
    changed, message = _key(
        [*paths, "--frozen", str(frozen), "--out", str(tmp_path / "v2"), *common]
    )
    assert changed == 13
    assert "baseline_is_frozen': False" in message

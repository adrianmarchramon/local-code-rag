"""Phase 4, Step 6: the evaluator runs the real composition, the ablation and the rule.

Synthetic repository and the versioned synthetic golden v2 example (ex01/ex02 dev, ex03/ex04
holdout); fake embedder and fake reranker. The holdout IDs must never reach the ablation's
file or output.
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
from src.errors import InvalidQueryError
from src.evaluation import ablation
from src.evaluation import retrieval as ev
from src.evaluation.ablation import ALL_MODES, ModeRow, decide
from src.evaluation.retrieval import PipelineRetriever
from src.indexing import loading
from src.indexing.build_index import build_index_with_report, load_index_with_report
from src.indexing.vector_store import ChromaIndexStore
from src.ingestion.chunker import chunk_documents
from src.ingestion.loader import load_repository
from src.retrieval import retriever as retriever_module
from src.retrieval.retriever import Mode, RerankerSlot, build_retriever, retrieve

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_V2 = REPO_ROOT / "eval" / "retrieval_golden_v2.example.json"
FILES = {  # the synthetic repository the v2 example is labelled against
    "src/auth.py": 'def verify_token(t):\n    return t == "ok"\n\n\nMAX_RETRIES = 3\n',
    "src/rows.py": "def read_rows(path):\n    return []\n",
    "docs/rows.md": "# Rows\n\nRows are read by read_rows.\n",
}
HOLDOUT_IDS = ("ex03", "ex04")


# --- the rule (pure) ---------------------------------------------------------------------------


def _row(
    mode: str, mrr5: float, hit5: float, regressions: int = 0, p95_ms: float = 1000.0
) -> ModeRow:
    return ModeRow(
        mode=mode,
        chunk={"chunk_mrr@5": mrr5, "chunk_hit@5": hit5},
        file={},
        chunk_by_lang={},
        chunk_by_kind={},
        ranks={},
        regressions=tuple((f"q{i}", "left the top 5") for i in range(regressions)),
        p50_ms=p95_ms / 2,
        p95_ms=p95_ms,
    )


def _votes() -> dict[str, ModeRow]:
    """The vote modes, weak and with a regression, so they never decide these cases."""
    return {
        "vector_rerank_vote": _row("vector_rerank_vote", 0.1, 0.1, regressions=1),
        "hybrid_rerank_vote": _row("hybrid_rerank_vote", 0.1, 0.1, regressions=1),
    }


def test_a_mode_with_any_regression_is_discarded_even_with_the_best_mrr() -> None:
    rows = {
        "vector": _row("vector", 0.60, 0.76),
        "hybrid": _row("hybrid", 0.70, 0.80, regressions=1),
        "vector_rerank": _row("vector_rerank", 0.65, 0.80),
        "hybrid_rerank": _row("hybrid_rerank", 0.64, 0.82),
        **_votes(),
    }

    decision = decide(rows)

    assert decision.excluded == {"hybrid": 1, "vector_rerank_vote": 1, "hybrid_rerank_vote": 1}
    assert decision.order == ("vector_rerank", "hybrid_rerank", "vector")
    assert decision.winner == "vector_rerank"
    assert not decision.stop


def test_ties_go_to_hit5_then_fewer_components_then_the_lower_p95() -> None:
    by_hit = decide(
        {
            "vector": _row("vector", 0.5, 0.7),
            "hybrid": _row("hybrid", 0.6, 0.7),
            "vector_rerank": _row("vector_rerank", 0.6, 0.8),
            "hybrid_rerank": _row("hybrid_rerank", 0.6, 0.75),
            **_votes(),
        }
    )
    by_components = decide(
        {
            "vector": _row("vector", 0.5, 0.7),
            "hybrid": _row("hybrid", 0.6, 0.8, p95_ms=9000),
            "vector_rerank": _row("vector_rerank", 0.5, 0.8, p95_ms=100),
            "hybrid_rerank": _row("hybrid_rerank", 0.6, 0.8, p95_ms=50),
            **_votes(),
        }
    )
    by_p95 = decide(
        {
            "vector": _row("vector", 0.5, 0.7),
            "hybrid": _row("hybrid", 0.6, 0.8, p95_ms=900),
            "vector_rerank": _row("vector_rerank", 0.6, 0.8, p95_ms=800),
            "hybrid_rerank": _row("hybrid_rerank", 0.4, 0.8),
            **_votes(),
        }
    )

    assert by_hit.winner == "vector_rerank"
    assert by_components.winner == "hybrid"  # 2 components beat 3, whatever the p95
    assert by_p95.winner == "vector_rerank"


def test_vector_winning_means_stop_and_ask() -> None:
    decision = decide(
        {
            "vector": _row("vector", 0.6, 0.76),
            "hybrid": _row("hybrid", 0.7, 0.8, regressions=2),
            "vector_rerank": _row("vector_rerank", 0.5, 0.7),
            "hybrid_rerank": _row("hybrid_rerank", 0.9, 0.9, regressions=1),
            **_votes(),
        }
    )

    assert decision.winner == "vector"
    assert decision.stop


def test_the_rule_needs_every_decision_mode() -> None:
    with pytest.raises(InvalidQueryError, match="missing"):
        decide({"vector": _row("vector", 0.5, 0.5)})


# --- the evaluator runs what retrieve() runs ---------------------------------------------------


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


@pytest.mark.parametrize("mode", list(Mode))
def test_the_adapter_returns_the_same_top5_as_retrieve(
    indexed: tuple[Path, Path], mode: Mode, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, rules = indexed
    monkeypatch.setattr(config, "RETRIEVAL_MODE", mode.value)
    nodes = chunk_documents(load_repository(root, rules_file=rules))
    loaded = load_index_with_report(nodes, repo_path=root)
    try:
        pipeline = build_retriever(loaded.index, nodes, node_digest=loaded.manifest.node_digest)
        question = "how is a token verified and rows read"

        ranked = PipelineRetriever(pipeline, mode).rank(question, 20)
        returned = retrieve(loaded.index, nodes, question)
    finally:
        loaded.close()

    assert [c.node_id for c in ranked[:5]] == [n.node.node_id for n in returned]
    assert [c.score for c in ranked[:5]] == [n.score for n in returned]


def _ev(argv: list[str]) -> tuple[int, str]:
    out = StringIO()
    return ev.main(argv, stdout=out), out.getvalue()


def test_the_evaluator_measures_a_mode_and_keeps_baselines_vector_only(
    indexed: tuple[Path, Path], tmp_path: Path
) -> None:
    root, rules = indexed
    base = ["--golden", str(EXAMPLE_V2), "--repo", str(root), "--rules-file", str(rules)]

    code, output = _ev([*base, "--mode", "hybrid_rerank"])
    refused, message = _ev([*base, "--mode", "hybrid", "--write-baseline", str(tmp_path / "b")])

    assert code == 0
    assert "Retriever retriever-hybrid_rerank" in output
    assert refused == 2
    assert "vector-only" in message
    assert not (tmp_path / "b").exists()


# --- the ablation CLI --------------------------------------------------------------------------


def test_the_ablation_reads_only_dev_checks_the_baseline_and_applies_the_rule(
    indexed: tuple[Path, Path], tmp_path: Path
) -> None:
    root, rules = indexed
    common = ["--repo", str(root), "--rules-file", str(rules)]
    baseline = tmp_path / "baseline_v2.json"
    code, _ = _ev(
        ["--golden", str(EXAMPLE_V2), *common, "--split", "all", "--write-baseline", str(baseline)]
    )
    assert code == 0
    record_path = tmp_path / "ablation.json"
    args = ["--golden", str(EXAMPLE_V2), "--baseline", str(baseline), *common]

    out = StringIO()
    code = ablation.main([*args, "--out", str(record_path)], stdout=out)
    again = StringIO()
    refused = ablation.main([*args, "--out", str(record_path)], stdout=again)
    second_path = tmp_path / "ablation2.json"
    ablation.main([*args, "--out", str(second_path)], stdout=StringIO())

    assert code == 0
    assert refused == 2
    text = record_path.read_text(encoding="utf-8")
    for holdout in HOLDOUT_IDS:
        assert holdout not in text
        assert holdout not in out.getvalue()
    record = json.loads(text)
    assert record["split"] == "dev"
    assert record["queries"]["dev"] == 2
    assert tuple(record["modes"]) == ALL_MODES
    assert record["control"] == {"same_golden": True, "vector_matches_baseline_dev": True}
    assert record["modes"]["vector"]["regressions"]["count"] == 0
    assert record["decision"]["winner"] in ("vector", "hybrid", "vector_rerank", "hybrid_rerank")
    assert "src/" not in text
    other = json.loads(second_path.read_text(encoding="utf-8"))
    for mode in ALL_MODES:  # two runs, same ranks and metrics (latency aside)
        assert other["modes"][mode]["ranks"] == record["modes"][mode]["ranks"]
        assert other["modes"][mode]["chunk"] == record["modes"][mode]["chunk"]
    assert other["decision"] == record["decision"]

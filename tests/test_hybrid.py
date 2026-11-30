"""Phase 4, Step 2: hybrid candidates (synthetic repository, fake embedder, no Ollama)."""

from __future__ import annotations

import logging
from collections.abc import Iterator, Sequence
from pathlib import Path

import pytest
from fake_embedding import FakeEmbedding
from llama_index.core.schema import BaseNode

from src import config
from src.errors import CandidateMismatchError, ConfigurationError, InvalidQueryError
from src.indexing import loading
from src.indexing.build_index import build_index_with_report, load_index_with_report
from src.indexing.search import SearchHit, search
from src.indexing.vector_store import ChromaIndexStore
from src.ingestion.chunker import chunk_documents
from src.ingestion.loader import load_repository
from src.ingestion.rules import IngestionRules
from src.retrieval.bm25 import BM25Index
from src.retrieval.filters import NO_FILTER, Catalog, ResolvedFilter, RetrievalFilter, resolve
from src.retrieval.fusion import rrf
from src.retrieval.hybrid import HybridSearcher, dense_search

LANGUAGES = frozenset(IngestionRules().languages)
EQUAL = {"vector": 1.0, "bm25": 1.0}
SENTINEL = "zq_sentinel_hybrid_5521"


def _files() -> dict[str, str]:
    files = {
        "README.md": "# Readme\n\nHow the service starts and retries requests.\n",
        "src/auth.py": "def validate_token(token):\n    return token.ok\n\n\nMAX_RETRIES = 3\n",
        "src/client.py": "def send(request):\n    max_retries = 3\n    return request\n",
        "src/api/handlers.py": "def handle_request(req):\n    return req.body\n",
        "docs/guide.md": "# Guide\n\nHow requests are retried.\n\n## Tokens\n\nToken checks.\n",
    }
    for i in range(8):
        files[f"src/pkg/m{i}.py"] = f"def task_{i}(value):\n    return value * {i}\n"
    return files


@pytest.fixture
def loaded(tmp_path: Path) -> Iterator[tuple[loading.LoadResult, list[BaseNode]]]:
    root = tmp_path / "repo"
    for relative, text in _files().items():
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        (root / relative).write_text(text, encoding="utf-8")
    rules = tmp_path / "rules"
    rules.write_text("", encoding="utf-8")
    store = ChromaIndexStore(tmp_path / "vs", "code")
    build_index_with_report(root, store, FakeEmbedding(), rules_file=rules)
    nodes = list(chunk_documents(load_repository(root, rules_file=rules)))
    result = load_index_with_report(
        nodes, vector_store=store, embed_model=FakeEmbedding(), repo_path=root
    )
    yield result, nodes
    result.close()


def _searcher(
    result: loading.LoadResult, nodes: list[BaseNode], top_k: int = 5
) -> tuple[HybridSearcher, BM25Index]:
    lexical = BM25Index.build(nodes)
    searcher = HybridSearcher(
        dense_search(result.index),
        lexical,
        node_digest=result.manifest.node_digest,
        top_k=top_k,
        rrf_k=60,
        weights=EQUAL,
    )
    return searcher, lexical


@pytest.mark.parametrize("requested", [RetrievalFilter(), RetrievalFilter(directory="src")])
def test_the_union_is_both_branches_fused_with_their_ranks(
    loaded: tuple[loading.LoadResult, list[BaseNode]], requested: RetrievalFilter
) -> None:
    result, nodes = loaded
    where = resolve(requested, Catalog.from_nodes(nodes), LANGUAGES)
    searcher, lexical = _searcher(result, nodes)
    query = "retries requests token"

    out = searcher.candidates(query, where=where)

    dense = search(result.index, query, top_k=5, where=where)
    sparse = lexical.search(query, top_k=5, where=where)
    expected = rrf(
        {"vector": [h.node_id for h in dense], "bm25": [h.node_id for h in sparse]},
        k=60,
        weights=EQUAL,
    )
    assert [c.node_id for c in out.candidates] == [f.node_id for f in expected]
    assert [c.fused_score for c in out.candidates] == [f.score for f in expected]
    assert len(out.candidates) <= 10
    assert len({c.node_id for c in out.candidates}) == len(out.candidates)
    by_id = {c.node_id: c for c in out.candidates}
    assert all(by_id[h.node_id].vector_rank == h.rank for h in dense)
    assert all(by_id[h.node_id].cosine == h.cosine for h in dense)
    assert all(by_id[h.node_id].bm25_rank == h.rank for h in sparse)
    assert all(by_id[h.node_id].bm25_score == h.score for h in sparse)
    assert (out.vector_hits, out.bm25_hits) == (len(dense), len(sparse))
    assert out.overlap == len(dense) + len(sparse) - len(out.candidates)
    assert all(where.accepts(c.node.metadata) for c in out.candidates)
    assert all(c.node is lexical.node(c.node_id) for c in out.candidates)


def test_the_lexical_branch_recovers_what_the_dense_branch_misses(
    loaded: tuple[loading.LoadResult, list[BaseNode]],
) -> None:
    result, nodes = loaded
    lexical = BM25Index.build(nodes)
    target = next(n.node_id for n in nodes if "validate_token" in n.get_content())
    others = [n.node_id for n in nodes if n.node_id != target]

    def blind(query: str, *, top_k: int, where: ResolvedFilter) -> Sequence[SearchHit]:
        return [_hit(node_id, rank) for rank, node_id in enumerate(others[:top_k], start=1)]

    searcher = HybridSearcher(
        blind, lexical, node_digest=result.manifest.node_digest, top_k=3, rrf_k=60, weights=EQUAL
    )

    out = searcher.candidates("token")

    assert target in {c.node_id for c in out.candidates}
    assert next(c for c in out.candidates if c.node_id == target).vector_rank is None


def _hit(node_id: str, rank: int) -> SearchHit:
    return SearchHit(rank, "x.py", None, 1, 1, "python", 0.5, 0.5, node_id, "")


def test_an_id_the_nodes_do_not_have_is_an_error_never_skipped(
    loaded: tuple[loading.LoadResult, list[BaseNode]],
) -> None:
    result, nodes = loaded

    def stray(query: str, *, top_k: int, where: ResolvedFilter) -> Sequence[SearchHit]:
        return [_hit("not-a-node", 1)]

    searcher = HybridSearcher(
        stray,
        BM25Index.build(nodes),
        node_digest=result.manifest.node_digest,
        top_k=3,
        rrf_k=60,
        weights=EQUAL,
    )

    with pytest.raises(CandidateMismatchError, match="do not have"):
        searcher.candidates("token")


def test_a_lexical_index_of_other_nodes_is_refused(
    loaded: tuple[loading.LoadResult, list[BaseNode]],
) -> None:
    result, nodes = loaded

    with pytest.raises(CandidateMismatchError, match="other nodes"):
        HybridSearcher(
            dense_search(result.index),
            BM25Index.build(nodes[:-1]),
            node_digest=result.manifest.node_digest,
            top_k=3,
            rrf_k=60,
            weights=EQUAL,
        )


def test_invalid_settings_are_refused_at_construction(
    loaded: tuple[loading.LoadResult, list[BaseNode]],
) -> None:
    result, nodes = loaded
    lexical = BM25Index.build(nodes)
    digest = result.manifest.node_digest
    dense = dense_search(result.index)

    with pytest.raises(InvalidQueryError, match="top_k"):
        HybridSearcher(dense, lexical, node_digest=digest, top_k=0, rrf_k=60, weights=EQUAL)
    with pytest.raises(ConfigurationError, match="RRF k"):
        HybridSearcher(dense, lexical, node_digest=digest, top_k=3, rrf_k=0, weights=EQUAL)
    with pytest.raises(ConfigurationError, match="exactly the branches"):
        HybridSearcher(
            dense, lexical, node_digest=digest, top_k=3, rrf_k=60, weights={"vector": 1.0}
        )


def test_from_settings_reads_the_configured_values(
    loaded: tuple[loading.LoadResult, list[BaseNode]], monkeypatch: pytest.MonkeyPatch
) -> None:
    result, nodes = loaded
    monkeypatch.setattr(config, "RETRIEVE_TOP_K", 4)

    searcher = HybridSearcher.from_settings(
        result.index, BM25Index.build(nodes), node_digest=result.manifest.node_digest
    )

    assert searcher.top_k == 4
    assert len(searcher.candidates("token requests").candidates) <= 8


def test_a_filter_that_matches_nothing_gives_no_candidates(
    loaded: tuple[loading.LoadResult, list[BaseNode]],
) -> None:
    result, nodes = loaded
    searcher, _ = _searcher(result, nodes)
    where = resolve(RetrievalFilter(language="yaml"), Catalog.from_nodes(nodes), LANGUAGES)

    out = searcher.candidates("token", where=where)

    assert out.candidates == ()
    assert (out.vector_hits, out.bm25_hits, out.overlap) == (0, 0, 0)


def test_logs_carry_counts_never_the_query(
    loaded: tuple[loading.LoadResult, list[BaseNode]], caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    result, nodes = loaded
    searcher, _ = _searcher(result, nodes)

    searcher.candidates(f"{SENTINEL} token", where=NO_FILTER)

    assert "hybrid.done" in caplog.text
    assert SENTINEL not in caplog.text

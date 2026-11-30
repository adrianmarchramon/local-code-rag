"""Phase 4, Step 2: the lexical branch against a naive BM25 oracle (synthetic nodes only).

The oracle below recomputes every score from scratch (no inverted index): for each accepted
document, for each distinct query term, ``idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl /
avgdl))`` with whole-index statistics. Order and scores must match on synthetic corpora with
filters and ties. The capable-of-failing cases show what each design rule buys.
"""

from __future__ import annotations

import json
import logging
import math
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
from llama_index.core.schema import BaseNode, TextNode

from src.errors import CandidateMismatchError, ConfigurationError, InvalidQueryError
from src.indexing.build_index import ExitCode, exit_code_for
from src.ingestion.chunker import chunk_documents
from src.ingestion.digest import nodes_digest
from src.ingestion.loader import load_repository
from src.ingestion.rules import IngestionRules
from src.retrieval.bm25 import BM25_B, BM25_K1, BM25Index, bm25_document, idf
from src.retrieval.code_tokenizer import CODE_TOKENIZER
from src.retrieval.filters import Catalog, ResolvedFilter, RetrievalFilter, resolve

REPO_ROOT = Path(__file__).resolve().parents[1]
LANGUAGES = frozenset(IngestionRules().languages)
HIDDEN = ["size_bytes", "num_lines", "content_hash", "directory", "start_line", "end_line"]
SENTINEL = "zq_sentinel_lexical_7731"


def node(node_id: str, path: str, text: str, symbol: str | None = None) -> TextNode:
    directory = path.rsplit("/", 1)[0] if "/" in path else ""
    language = "markdown" if path.endswith(".md") else "python"
    metadata: dict[str, str | int] = {
        "file_path": path,
        "language": language,
        "size_bytes": 1,
        "num_lines": 1,
        "content_hash": "f" * 64,
        "directory": directory,
    }
    if symbol is not None:
        metadata["symbol"] = symbol
    metadata.update({"start_line": 1, "end_line": 1})
    return TextNode(
        id_=node_id,
        text=text,
        metadata=metadata,
        excluded_embed_metadata_keys=list(HIDDEN),
        excluded_llm_metadata_keys=list(HIDDEN),
    )


def oracle(
    nodes: list[BaseNode], query: str, where: ResolvedFilter | None, top_k: int
) -> list[tuple[str, float]]:
    """Naive BM25: whole-index statistics, filter applied to the candidates, zeros dropped."""
    documents = [CODE_TOKENIZER.document_terms(bm25_document(n)) for n in nodes]
    lengths = [CODE_TOKENIZER.source_length(bm25_document(n)) for n in nodes]
    avgdl = sum(lengths) / len(lengths)
    total = len(nodes)
    results = []
    for n, terms, dl in zip(nodes, documents, lengths, strict=True):
        if where is not None and not where.accepts(n.metadata):
            continue
        score = 0.0
        for term in CODE_TOKENIZER.query_terms(query):
            tf = terms.count(term)
            if tf == 0:
                continue
            df = sum(1 for other in documents if term in other)
            weight = math.log(1 + (total - df + 0.5) / (df + 0.5))
            score += (
                weight * tf * (BM25_K1 + 1) / (tf + BM25_K1 * (1 - BM25_B + BM25_B * dl / avgdl))
            )
        if score > 0:
            results.append((n.node_id, score))
    return sorted(results, key=lambda r: (-r[1], r[0]))[:top_k]


def corpus() -> list[BaseNode]:
    return [
        node(
            "n01",
            "src/auth.py",
            "def validate_token(token):\n    return token.ok",
            "validate_token",
        ),
        node("n02", "src/auth.py", "MAX_RETRIES = 3\nretry the request", "MAX_RETRIES"),
        node("n03", "src/client.py", "max_retries = 3\nretry the request", "max_retries"),
        node("n04", "src/api/handlers.py", "def handle_request(req):\n    return req.body"),
        node("n05", "src/api_v2/routes.py", "def route(path):\n    return path.upper()"),
        node("n06", "docs/guide.md", "# Guide\n\nHow a request is retried and routed."),
        node("n07", "docs/guide.md", "# Tokens\n\nA token is validated before the request."),
        node("n08", "README.md", "# Readme\n\nThe request token, the request body, the request."),
        node("n09", "src/util.py", "def getUserID(user):\n    return user.id", "getUserID"),
        node("n10", "src/util.py", "def HTTPServer():\n    pass", "HTTPServer"),
    ]


def resolved(nodes: list[BaseNode], **requested: str) -> ResolvedFilter:
    return resolve(RetrievalFilter(**requested), Catalog.from_nodes(nodes), LANGUAGES)


QUERIES = ["request", "token", "MAX_RETRIES", "retry request token", "user id", "nothing_here"]
WHERES = [
    {},
    {"directory": "src"},
    {"language": "markdown"},
    {"file_path": "src/auth.py"},
    {"directory": "src/api"},
]


@pytest.mark.parametrize("query", QUERIES)
@pytest.mark.parametrize("requested", WHERES, ids=[repr(w) for w in WHERES])
def test_order_and_scores_equal_the_naive_oracle(query: str, requested: dict[str, str]) -> None:
    nodes = corpus()
    where = resolved(nodes, **requested)
    index = BM25Index.build(nodes)

    hits = index.search(query, top_k=20, where=where)
    expected = oracle(nodes, query, where, 20)

    assert [h.node_id for h in hits] == [i for i, _ in expected]
    assert [h.score for h in hits] == pytest.approx([s for _, s in expected], rel=1e-12)
    assert [h.rank for h in hits] == list(range(1, len(hits) + 1))
    assert all(type(h.score) is float and h.score > 0 for h in hits)


def test_the_oracle_holds_on_a_chunked_synthetic_repository(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    files = {
        "src/a.py": "def parse_config(path):\n    return open(path).read()\n\n\n"
        "def load_settings(name):\n    return parse_config(name)\n",
        "src/b.py": "class TokenStore:\n    def get_token(self, key):\n        return key\n",
        "docs/x.md": "# Config\n\nHow the config is parsed.\n\n## Tokens\n\nWhere tokens live.\n",
    }
    for relative, text in files.items():
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        (root / relative).write_text(text, encoding="utf-8")
    rules = tmp_path / "rules"
    rules.write_text("", encoding="utf-8")
    nodes = list(chunk_documents(load_repository(root, rules_file=rules)))
    index = BM25Index.build(nodes)

    for query in ("config", "token", "parse_config", "TokenStore", "how tokens live"):
        hits = index.search(query, top_k=5)
        expected = oracle(nodes, query, None, 5)
        assert [h.node_id for h in hits] == [i for i, _ in expected]
        assert [h.score for h in hits] == pytest.approx([s for _, s in expected], rel=1e-12)


def test_ties_break_by_node_id_whatever_the_insertion_order() -> None:
    twin_b = node("b_twin", "src/same.py", "def same(x):\n    return x")
    twin_a = node("a_twin", "src/same.py", "def same(x):\n    return x")

    hits = BM25Index.build([twin_b, twin_a]).search("same", top_k=5)

    assert [h.node_id for h in hits] == ["a_twin", "b_twin"]
    assert hits[0].score == hits[1].score


def test_the_query_token_finds_the_chunk_with_validate_token() -> None:
    nodes = [
        node("n1", "src/auth.py", "def validate_token(raw):\n    return raw"),
        node("n2", "src/other.py", "def unrelated(raw):\n    return raw"),
    ]

    hits = BM25Index.build(nodes).search("token", top_k=5)

    assert [h.node_id for h in hits] == ["n1"]  # whole-word tokens alone would find nothing


def test_the_query_max_retries_puts_the_constant_ahead_of_the_variable() -> None:
    # The variable's ID sorts first: a case-blind tokenizer ties them and lists it first.
    nodes = [
        node("a_variable", "src/x.py", "max_retries = 3"),
        node("b_constant", "src/x.py", "MAX_RETRIES = 3"),
        node("c_other", "src/x.py", "timeout = 3"),
    ]

    hits = BM25Index.build(nodes).search("MAX_RETRIES", top_k=5)

    assert [h.node_id for h in hits] == ["b_constant", "a_variable"]
    assert hits[0].score > hits[1].score


def test_an_excluded_node_is_never_returned_even_when_it_is_the_best() -> None:
    nodes = corpus()
    index = BM25Index.build(nodes)
    unfiltered = index.search("request", top_k=20)
    assert unfiltered[0].node_id == "n08"  # README.md is the best match without a filter
    where = resolved(nodes, directory="src")

    hits = index.search("request", top_k=20, where=where)

    assert "n08" not in {h.node_id for h in hits}
    assert hits
    assert all(where.accepts(index.node(h.node_id).metadata) for h in hits)
    # Statistics are global: a filter removes candidates, it never changes a score.
    scores = {h.node_id: h.score for h in unfiltered}
    assert all(h.score == scores[h.node_id] for h in hits)


def test_a_filter_that_matches_nothing_and_an_unmatched_query_return_nothing() -> None:
    nodes = corpus()
    index = BM25Index.build(nodes)

    assert index.search("request", top_k=5, where=resolved(nodes, language="yaml")) == ()
    assert index.search("nothing_here", top_k=5) == ()
    assert index.search("¿?", top_k=5) == ()


def test_zero_scores_are_dropped_so_fewer_than_top_k_come_back() -> None:
    hits = BM25Index.build(corpus()).search("getUserID", top_k=20)

    assert [h.node_id for h in hits] == ["n09"]


def test_labels_are_not_indexed_only_metadata_values_and_text() -> None:
    nodes = corpus()
    document = bm25_document(nodes[0])

    assert (
        document
        == "src/auth.py\npython\nvalidate_token\n\ndef validate_token(token):\n    return token.ok"
    )
    assert "file_path" not in document
    assert "f" * 64 not in document  # a hidden value (content_hash)
    assert "search_document" not in document
    # With the "file_path:" / "language:" labels, every document would match these words.
    index = BM25Index.build(nodes)
    assert index.search("path", top_k=20) != ()  # n05's text says "path"
    assert {h.node_id for h in index.search("path", top_k=20)} == {"n05"}
    assert index.search("language", top_k=20) == ()


def test_building_and_searching_never_mutate_the_nodes() -> None:
    nodes = corpus()
    before = [
        (n.node_id, n.get_content(), dict(n.metadata), list(n.excluded_embed_metadata_keys), n.hash)
        for n in nodes
    ]

    BM25Index.build(nodes).search("request token", top_k=5)

    after = [
        (n.node_id, n.get_content(), dict(n.metadata), list(n.excluded_embed_metadata_keys), n.hash)
        for n in nodes
    ]
    assert after == before


def test_the_index_keeps_the_node_digest_and_refuses_repeated_ids() -> None:
    nodes = corpus()
    index = BM25Index.build(nodes)

    assert index.digest == nodes_digest(nodes)
    assert len(index) == len(nodes)
    assert "n01" in index
    assert "missing" not in index
    with pytest.raises(CandidateMismatchError, match="repeat a node ID"):
        BM25Index.build([*nodes, node("n01", "src/dup.py", "dup")])
    with pytest.raises(CandidateMismatchError, match="do not have") as raised:
        index.node("missing")
    assert exit_code_for(raised.value) is ExitCode.INDEX_STALE


def test_invalid_parameters_are_refused() -> None:
    index = BM25Index.build(corpus())

    for bad in (0, -1, True, 2.5):
        with pytest.raises(InvalidQueryError, match="top_k"):
            index.search("request", top_k=bad)  # type: ignore[arg-type]
    with pytest.raises(ConfigurationError, match="k1"):
        BM25Index.build(corpus(), k1=0.0)
    with pytest.raises(ConfigurationError, match="k1"):
        BM25Index.build(corpus(), b=1.5)


def test_idf_is_never_negative() -> None:
    assert idf(10, 10) > 0
    assert idf(1, 1) > 0
    assert idf(10, 1) > idf(10, 9)


def test_logs_carry_counts_never_the_query_or_the_content(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    nodes = [*corpus(), node("s1", "src/s.py", f"value = {SENTINEL}")]

    hits = BM25Index.build(nodes).search(f"{SENTINEL} request", top_k=5)

    assert hits
    assert "bm25.built" in caplog.text
    assert "bm25.done" in caplog.text
    assert SENTINEL not in caplog.text


CHILD = textwrap.dedent(
    """
    import json, sys
    sys.path.insert(0, sys.argv[1])
    sys.path.insert(0, sys.argv[2])
    from test_bm25 import corpus
    from src.retrieval.bm25 import BM25Index
    index = BM25Index.build(corpus())
    print(json.dumps({q: [[h.node_id, h.score] for h in index.search(q, top_k=20)]
                      for q in ("request", "token", "retry", "the", "def")}))
    """
)


def test_the_same_order_and_scores_in_processes_with_different_hash_seeds() -> None:
    outputs = []
    for seed in ("1", "4242"):
        env = dict(os.environ, PYTHONHASHSEED=seed)
        done = subprocess.run(  # noqa: S603 (this interpreter and a literal script)
            [sys.executable, "-c", CHILD, str(REPO_ROOT), str(REPO_ROOT / "tests")],
            capture_output=True,
            text=True,
            env=env,
            timeout=120,
            check=False,
        )
        assert done.returncode == 0, done.stderr[-2000:]
        outputs.append(json.loads(done.stdout.strip().splitlines()[-1]))

    assert outputs[0] == outputs[1]
    assert outputs[0]["request"]

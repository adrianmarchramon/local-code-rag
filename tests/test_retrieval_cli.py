"""Phase 4, Step 6: the retrieval CLI on a synthetic repository (never the corpus).

The fake embedder replaces Ollama and the fake reranker replaces the weights (except where
the missing weights are the point). The query carries a sentinel that must never reach the
output or the logs.
"""

from __future__ import annotations

import json
import logging
import subprocess
import sys
from collections.abc import Iterator
from io import StringIO
from pathlib import Path

import pytest
from fake_embedding import FakeEmbedding
from fake_reranker import FakeReranker

from src import config
from src.indexing import loading
from src.indexing.build_index import build_index_with_report
from src.indexing.vector_store import ChromaIndexStore
from src.retrieval import cli
from src.retrieval import retriever as retriever_module
from src.retrieval.retriever import Mode, RerankerSlot

REPO_ROOT = Path(__file__).resolve().parents[1]
SENTINEL = "zqsentinelcli7741"
FILES = {
    "src/session/checks.py": (
        "def confirm_session_key(raw_key, secret):\n"
        "    if sign_value(secret, raw_key.payload) != raw_key.signature:\n"
        "        raise PermissionError('bad \\x1b[31msignature')\n"
        "    return raw_key.claims\n"
    ),
    "src/api/routes.py": "def route_session(request):\n    return request.session\n",
    "src/api_v2/routes.py": "def route_session_v2(request):\n    return request.session.key\n",
    "docs/sessions.md": "# Sessions\n\nHow a session key is checked.\n",
}


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[Path, Path]]:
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


def _run(root: Path, rules: Path, *args: str) -> tuple[int, str]:
    out = StringIO()
    code = cli.main(
        [f"session key checked {SENTINEL}", "--repo", str(root), "--rules-file", str(rules), *args],
        stdout=out,
    )
    return code, out.getvalue()


def test_the_default_output_has_locations_scores_and_branch_ranks_but_no_code(
    repo: tuple[Path, Path], caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    root, rules = repo

    code, text = _run(root, rules, "--mode", "hybrid_rerank")

    assert code == 0
    assert "RESULT: OK" in text
    assert "mode hybrid_rerank" in text
    assert "src/session/checks.py:1-4" in text
    assert "score 0." in text  # with a reranker, the public score is a sigmoid
    assert "def confirm_session_key" not in text
    assert SENTINEL not in text
    assert SENTINEL not in caplog.text


def test_show_prints_the_code_with_control_characters_escaped(repo: tuple[Path, Path]) -> None:
    root, rules = repo

    code, text = _run(root, rules, "--mode", "hybrid", "--show")

    assert code == 0
    assert "def confirm_session_key" in text
    assert "\x1b" not in text
    assert "\\x1b[31m" in text
    assert "score -" in text  # no reranker: no comparable score (F4-R5)


def test_json_carries_ranks_per_branch_and_never_the_code(repo: tuple[Path, Path]) -> None:
    root, rules = repo

    code, text = _run(root, rules, "--mode", "hybrid", "--json", "--top-n", "3")

    body = json.loads(text)
    assert code == 0
    assert body["mode"] == "hybrid"
    assert len(body["items"]) == 3
    assert all("text" not in item for item in body["items"])
    assert {"vector_rank", "bm25_rank", "fused_score", "score", "node_id"} <= set(body["items"][0])


def test_file_and_directory_filters_reach_both_branches(repo: tuple[Path, Path]) -> None:
    root, rules = repo

    _, by_dir = _run(root, rules, "--mode", "hybrid", "--json", "--directory", "src/api")
    _, by_file = _run(root, rules, "--mode", "hybrid", "--json", "--file", "docs/sessions.md")

    assert {i["file_path"] for i in json.loads(by_dir)["items"]} == {"src/api/routes.py"}
    assert {i["file_path"] for i in json.loads(by_file)["items"]} == {"docs/sessions.md"}


@pytest.mark.parametrize(
    "args",
    [
        ("--directory", "nowhere"),
        ("--file", "src/missing.py"),
        ("--language", "klingon"),
        ("--top-n", "0"),
    ],
)
def test_usage_errors_exit_2(repo: tuple[Path, Path], args: tuple[str, str]) -> None:
    root, rules = repo

    code, text = _run(root, rules, "--mode", "hybrid", *args)

    assert code == 2
    assert "RESULT: FAIL (exit 2 USAGE)" in text


def test_an_empty_query_exits_2_before_loading_anything(repo: tuple[Path, Path]) -> None:
    root, rules = repo
    out = StringIO()

    code = cli.main(["   ", "--repo", str(root), "--rules-file", str(rules)], stdout=out)

    assert code == 2
    assert "empty" in out.getvalue()


def test_a_rerank_mode_without_weights_exits_36_and_never_falls_back(
    repo: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, rules = repo
    monkeypatch.setattr(config, "RERANK_MODEL_DIR", tmp_path / "no-weights")
    monkeypatch.setattr(
        retriever_module,
        "PROCESS_RERANKER",
        RerankerSlot(retriever_module._load_configured_reranker),
    )

    code, text = _run(root, rules, "--mode", "vector_rerank")

    assert code == 36
    assert "make provision-reranker" in text
    assert "onnxruntime" not in sys.modules  # the files are checked before onnxruntime


def test_the_mode_names_are_one_list() -> None:
    assert cli.MODES == config.RETRIEVAL_MODES == tuple(m.value for m in Mode)


def test_the_retriever_module_runs_the_cli() -> None:
    done = subprocess.run(
        [sys.executable, "-m", "src.retrieval.retriever", "--help"],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        timeout=60,
        check=False,
    )

    assert done.returncode == 0
    assert "--directory" in done.stdout

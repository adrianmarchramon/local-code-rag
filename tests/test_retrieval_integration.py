"""Phase 4, Step 7: the complete retriever with the real models (Ollama + the ONNX reranker).

Marked ``integration``; no skip: without Ollama, the models or the weights it fails. The
whole retrieval runs in a fresh interpreter (onnxruntime never enters the pytest process),
over a synthetic repository indexed into a temporary store with the real embedder:

* the document's ``validate_token`` scenario, with five distractors that share "token" or
  "validate": the lexical branch must put the definition first (``hybrid`` and
  ``hybrid_rerank``); the vector position is recorded, not asserted;
* a conceptual question whose answer (``backoff_delay``) shares no word with it, next to a
  FAQ that shares several: the frozen default mode (``vector``) must put the answer first.
  ``hybrid_rerank``'s position is recorded, not asserted: on the first run (2026-12-01) the
  reranker put the FAQ, which paraphrases the question, first and the answer second (the
  bias of section 15.10). The assertion was dropped after that run with the owner's OK,
  as a documented finding (section 16); fragments and distractors were not changed;
* its Spanish variant is recorded, not asserted (F4-P8).

The fragments were written before the first run and are not adjusted to make it pass
(section 15.10 warns that the reranker rewards paraphrases of the question).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from collections.abc import Callable
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration

REPO_ROOT = Path(__file__).resolve().parents[1]
RecordProperty = Callable[[str, object], None]

FILES = {
    "auth/session_guard.py": (
        "def validate_token(token):\n"
        '    """Reject a session token that is malformed or expired."""\n'
        "    if len(token.value) != 32:\n"
        "        return False\n"
        "    return not token.expired\n"
    ),
    "text/lexer.py": (
        "def next_token(stream):\n"
        '    """Split the stream into tokens, one at a time."""\n'
        "    return stream.pop(0) if stream else None\n"
    ),
    "billing/forms.py": (
        "def validate_amount(form):\n"
        "    if form.amount <= 0:\n"
        "        raise ValueError('amount must be positive')\n"
        "    return form.amount\n"
    ),
    "cli/options.py": (
        "def parse_token_flag(argv):\n"
        "    return argv[argv.index('--token') + 1] if '--token' in argv else None\n"
    ),
    "storage/limits.py": (
        "def token_bucket(rate, capacity):\n"
        "    return {'rate': rate, 'capacity': capacity, 'level': capacity}\n"
    ),
    "docs/tokens.md": (
        "# Tokens\n\nA token is a short string handed out by the gateway team, who also "
        "validate it.\n"
    ),
    "net/retry_policy.py": "def backoff_delay(attempt):\n    return min(30, 2 ** attempt)\n",
    "docs/faq.md": (
        "# FAQ\n\nHow long do we wait for a reply? Support mail is answered after two days.\n"
    ),
}
IDENTIFIER = "validate_token"
CONCEPT = "how long do we wait before trying again after something breaks?"
CONCEPT_ES = "¿cuánto esperamos antes de volver a intentarlo cuando algo se rompe?"
MODES = ("vector", "hybrid", "vector_rerank", "hybrid_rerank")
CHILD = textwrap.dedent(
    """
    import json, sys
    sys.path.insert(0, sys.argv[1])
    from pathlib import Path
    from src.indexing.build_index import build_index_with_report, load_index_with_report
    from src.indexing.embeddings import get_embedding_model
    from src.indexing.vector_store import ChromaIndexStore
    from src.ingestion.chunker import chunk_documents
    from src.ingestion.loader import load_repository
    from src.retrieval.retriever import Mode, RetrievalSettings, build_retriever
    work = Path(sys.argv[2]); root = work / "repo"
    files = json.loads(sys.argv[3]); questions = json.loads(sys.argv[4])
    for relative, text in files.items():
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        (root / relative).write_text(text, encoding="utf-8")
    rules = work / "rules"; rules.write_text("", encoding="utf-8")
    store = ChromaIndexStore(work / "vs", "code")
    build_index_with_report(root, store, get_embedding_model(), rules_file=rules)
    nodes = list(chunk_documents(load_repository(root, rules_file=rules)))
    loaded = load_index_with_report(nodes, vector_store=store, repo_path=root)
    settings = RetrievalSettings(Mode.HYBRID_RERANK, 5, 20, 60, (("vector", 1.0), ("bm25", 1.0)))
    pipeline = build_retriever(loaded.index, nodes, settings=settings)
    out = {}
    for key, question in questions.items():
        out[key] = {}
        for mode in sys.argv[5].split(","):
            report = pipeline.run(question, mode=mode)
            out[key][mode] = [str(i.node.metadata["file_path"]) for i in report.items]
    loaded.close()
    print(json.dumps(out))
    """
)


def _run(tmp_path: Path) -> dict[str, dict[str, list[str]]]:
    questions = {"identifier": IDENTIFIER, "concept": CONCEPT, "concept_es": CONCEPT_ES}
    env = {
        "PATH": "/usr/bin:/bin",
        "HOME": str(tmp_path / "home"),
        "XDG_CACHE_HOME": str(tmp_path / "home" / ".cache"),
        "ORT_DISABLE_TELEMETRY": "1",
        "REPO_PATH": str(tmp_path / "work" / "repo"),
    }
    for name in ("OLLAMA_BASE_URL", "EMBEDDING_MODEL", "RERANK_MODEL_DIR", "LOCAL_ALLOWED_HOSTS"):
        if name in os.environ:
            env[name] = os.environ[name]
    (tmp_path / "work").mkdir()
    done = subprocess.run(  # noqa: S603 (fixed argv: this interpreter and a literal script)
        [
            sys.executable, "-B", "-I", "-c", CHILD, str(REPO_ROOT), str(tmp_path / "work"),
            json.dumps(FILES), json.dumps(questions), ",".join(MODES),
        ],
        capture_output=True,
        text=True,
        env=env,
        timeout=600,
        check=False,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr[-3000:]
    result: dict[str, dict[str, list[str]]] = json.loads(done.stdout.strip().splitlines()[-1])
    return result


def _position(paths: list[str], target: str) -> int | None:
    return paths.index(target) + 1 if target in paths else None


def test_the_real_retriever_finds_the_identifier_and_the_concept(
    tmp_path: Path, record_property: RecordProperty
) -> None:
    outcome = _run(tmp_path)
    answer, definition = "net/retry_policy.py", "auth/session_guard.py"
    for mode in MODES:
        record_property(f"identifier_{mode}", _position(outcome["identifier"][mode], definition))
        record_property(f"concept_{mode}", _position(outcome["concept"][mode], answer))
        record_property(f"concept_es_{mode}", _position(outcome["concept_es"][mode], answer))

    assert outcome["identifier"]["hybrid"][0] == definition
    assert outcome["identifier"]["hybrid_rerank"][0] == definition
    assert outcome["concept"]["vector"][0] == answer  # the frozen default mode
    assert not (tmp_path / "home" / ".cache").exists()  # no telemetry or model cache written

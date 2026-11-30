"""Phase 4, Step 3: the real reranker (needs the provisioned weights; no Ollama).

onnxruntime is never imported in the pytest process (``tests/test_vector_store.py`` asserts
it is absent): each check runs the real model in a fresh interpreter, through the fence. No
skip: without the weights this fails and names ``make provision-reranker``.

* The answer outranks a distractor that shares *more* words with the query (a bag-of-words
  scorer, like the fake reranker, gets it wrong).
* Scoring in one batch equals scoring pair by pair, and two processes give the same logits.
* The Spanish query's position is recorded, not asserted (the model card lists en/zh).
Synthetic snippets only.
"""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap
from collections.abc import Callable
from pathlib import Path
from typing import TypedDict

import pytest
from fake_reranker import FakeReranker

from src.retrieval.reranker import Candidate

pytestmark = pytest.mark.integration

REPO_ROOT = Path(__file__).resolve().parents[1]
RecordProperty = Callable[[str, object], None]


class Outcome(TypedDict):
    order: list[str]
    single: list[float]
    batched: list[float]


ANSWER = Candidate(
    "answer",
    "src/auth.py",
    "verify_access_token",
    "def verify_access_token(token, key):\n"
    "    expected = hmac.new(key, token.payload, hashlib.sha256).digest()\n"
    "    if not hmac.compare_digest(expected, token.signature):\n"
    "        raise PermissionError('bad signature')\n"
    "    return token.claims\n",
)
DISTRACTOR = Candidate(  # more words in common with the query, but a changelog, not a check
    "distractor",
    "CHANGELOG.md",
    "Changelog > 1.2",
    "- checked in the access token rename\n"
    "- the token field is an access field now\n"
    "- how is: a typo fix in the README\n",
)
EN = "how is an access token checked?"
ES = "¿cómo se comprueba un token de acceso?"
CHILD = textwrap.dedent(
    """
    import json, sys
    sys.path.insert(0, sys.argv[1])
    from src.retrieval.reranker import Candidate, load_reranker
    cases = json.loads(sys.argv[2])
    reranker = load_reranker()
    out = {}
    for query, cands in cases.items():
        candidates = [Candidate(*c) for c in cands]
        rows = [reranker.encode_pair(query, c)[0] for c in candidates]
        single = [reranker._logits([row])[0] for row in rows]
        batched = reranker._logits(rows)
        ranked = reranker.rerank(query, candidates, top_n=len(candidates))
        order = [s.node_id for s in ranked.ranked]
        out[query] = {"order": order, "single": single, "batched": batched}
    print(json.dumps(out))
    """
)


def _run_real(tmp_path: Path) -> dict[str, Outcome]:
    cases = {
        q: [[c.node_id, c.file_path, c.symbol, c.text] for c in (DISTRACTOR, ANSWER)]
        for q in (EN, ES)
    }
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "XDG_CACHE_HOME": str(tmp_path / "c")}
    done = subprocess.run(  # noqa: S603 (fixed argv: this interpreter and a literal script)
        [sys.executable, "-B", "-I", "-c", CHILD, str(REPO_ROOT), json.dumps(cases)],
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-3000:]
    result: dict[str, Outcome] = json.loads(done.stdout)
    return result


def test_the_real_reranker_ranks_the_answer_first_deterministically(
    tmp_path: Path, record_property: RecordProperty
) -> None:
    first = _run_real(tmp_path / "one")
    second = _run_real(tmp_path / "two")

    assert first[EN]["order"][0] == "answer"
    # A bag-of-words scorer prefers the distractor: the cross-encoder is doing the work.
    assert (
        FakeReranker().rerank(EN, [DISTRACTOR, ANSWER], top_n=1).ranked[0].node_id == "distractor"
    )
    for query in (EN, ES):
        single, batched = first[query]["single"], first[query]["batched"]
        assert max(abs(a - b) for a, b in zip(single, batched, strict=True)) < 1e-4
        assert first[query] == second[query]
    record_property("spanish_answer_position", first[ES]["order"].index("answer") + 1)
    assert not (tmp_path / "one" / "c").exists()  # no telemetry cache was written

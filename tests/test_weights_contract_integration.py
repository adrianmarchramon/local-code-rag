"""Phase 4, Step 5 (owner's F4-R4): the reranker weights work from a read-only mount.

The Docker contract for Phase 8: the weights are provisioned on the host (``make
provision-reranker``) and mounted read-only at ``RERANK_MODEL_DIR``; nothing is downloaded
or written at run time. Here the real weights load and score inside ``bwrap`` with the whole
filesystem read-only and no network namespace, without copying them. No skip: without
``bwrap`` or the weights this fails.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from src import config

pytestmark = pytest.mark.integration

REPO_ROOT = Path(__file__).resolve().parents[1]
CHILD = textwrap.dedent(
    """
    import json, os, sys
    sys.path.insert(0, sys.argv[1])
    from src import config
    from src.retrieval.reranker import Candidate, load_reranker
    reranker = load_reranker()
    ranked = reranker.rerank(
        "how is an access token checked?",
        [Candidate("a", "src/auth.py", None, "def check(token):\\n    return token.valid"),
         Candidate("b", "docs/notes.md", None, "# Notes\\n\\nNothing about this.")],
        top_n=2,
    )
    print(json.dumps({
        "scored": ranked.scored,
        "model_dir_writable": os.access(config.RERANK_MODEL_DIR, os.W_OK),
        "telemetry": os.environ.get("ORT_DISABLE_TELEMETRY"),
    }))
    """
)


def test_the_real_weights_load_and_score_from_a_read_only_mount_without_network() -> None:
    bwrap = shutil.which("bwrap")
    assert bwrap is not None, "bwrap is required for this check (it never skips)"
    model_dir = config.RERANK_MODEL_DIR.resolve()
    assert model_dir.is_dir(), "provision the weights first: make provision-reranker"
    env = [
        "PATH=/usr/bin:/bin",
        "HOME=/tmp/home",
        "XDG_CACHE_HOME=/tmp/home/.cache",
        "ORT_DISABLE_TELEMETRY=1",
        f"RERANK_MODEL_DIR={model_dir}",
    ]
    command = [
        bwrap,
        "--ro-bind", "/", "/",
        "--dev", "/dev",
        "--proc", "/proc",
        "--tmpfs", "/tmp",  # noqa: S108 (a fresh tmpfs inside the sandbox)
        "--unshare-net",
        "--die-with-parent",
        "env", "-i", *env,
        sys.executable, "-B", "-I", "-c", CHILD, str(REPO_ROOT),
    ]  # fmt: skip

    done = subprocess.run(  # noqa: S603 (fixed argv: bwrap, this interpreter, a literal script)
        command, capture_output=True, text=True, timeout=300, check=False, env=dict(os.environ)
    )

    assert done.returncode == 0, done.stderr[-3000:]
    outcome = json.loads(done.stdout.strip().splitlines()[-1])
    assert outcome == {"scored": 2, "model_dir_writable": False, "telemetry": "1"}

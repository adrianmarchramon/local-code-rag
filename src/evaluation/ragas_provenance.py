"""Phase 7, Step 6 (B2): what identifies a run besides the frozen fingerprint.

The Phase 5 fingerprint covers ``src/generation`` and ``src/retrieval`` only. A change in the
harness between the baseline and the variant (how contexts are captured, how a metric is
scored, the judge's payload, the record) would pass unseen, so :func:`harness_sha256` hashes
every file that shapes a recorded value (:data:`HARNESS_FILES`) and goes into both header
sections and the record; ``compare`` refuses records with different ones.

:func:`captures_sha256` binds a judged record to the stage-1 captures it judged (the probe
judges the baseline's own captures again: equal digests); :func:`ollama_version` asks the
local server (loopback, the hardened client) so a server update between the arms is seen.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path
from typing import Final

_PROJECT_ROOT: Final = Path(__file__).absolute().parents[2]
HARNESS_FILES: Final = (
    "src/errors.py",
    "src/evaluation/generation.py",
    "src/evaluation/generation_golden.py",
    "src/evaluation/judge.py",
    "src/evaluation/ragas_adapter.py",
    "src/evaluation/ragas_capture.py",
    "src/evaluation/ragas_env.py",
    "src/evaluation/ragas_eval.py",
    "src/evaluation/ragas_metrics.py",
    "src/evaluation/ragas_protocol.py",
    "src/evaluation/ragas_provenance.py",
    "src/evaluation/ragas_record.py",
    "src/evaluation/ragas_references.py",
    "src/evaluation/ragas_scoring.py",
    "src/evaluation/ragas_state.py",
    "src/evaluation/ragas_variant.py",
    "src/indexing/embeddings.py",
    "src/ollama_client.py",
    "src/settings.py",
    "uv.lock",
)
OLLAMA_VERSION_TIMEOUT_S: Final = 30.0


def harness_sha256(root: Path = _PROJECT_ROOT, files: Sequence[str] = HARNESS_FILES) -> str:
    """sha256 over ``path sha256`` lines of :data:`HARNESS_FILES`, in that order."""
    lines = []
    for relative in files:
        digest = hashlib.sha256((root / relative).read_bytes()).hexdigest()
        lines.append(f"{relative} {digest}\n")
    return hashlib.sha256("".join(lines).encode("utf-8")).hexdigest()


def captures_sha256(run: Path, ids: Sequence[str]) -> str:
    """sha256 over the stage-1 capture files of ``ids`` (a missing one counts as missing)."""
    lines = []
    for question_id in ids:
        path = run / "gen" / f"{question_id}.json"
        digest = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else "missing"
        lines.append(f"{question_id} {digest}\n")
    return hashlib.sha256("".join(lines).encode("utf-8")).hexdigest()


def ollama_version(base_url: str) -> str:
    from src.ollama_client import OllamaHttpClient

    return OllamaHttpClient(base_url, OLLAMA_VERSION_TIMEOUT_S).version()

"""Phase 4, Step 7: the key test F4-P2, the frozen configuration against the vector baseline.

Two commands (``make freeze-retrieval``, ``make key-test``):

* ``--freeze`` (after the owner's Gate 2 OK) writes ``eval/retrieval_frozen.json``: the mode,
  the effective settings and the sha256 of every file under ``src/retrieval/``. Never
  overwritten without ``--overwrite``.
* the test itself runs **the frozen configuration** over all 56 golden v2 queries, through
  the same ``RetrievalPipeline.run()`` that ``retrieve()`` calls, and compares it with
  ``eval/retrieval_baseline_v2.json`` (owner's F4-P2):

  (i) no per-query regression on any of the 56 (a vector top-5 chunk stays in the top 5, an
      identifier at #1 stays at #1), from the ranks the baseline keeps for that purpose;
  (ii) on the holdout, chunk hit@5 and MRR@5 >= the vector baseline's and > on at least
      one, both sides computed from ranks with the same function.

It fails (never skips) when an input is missing or a hash does not match: the golden file,
the baseline file, the index and corpus identity, the code and the settings must all be the
frozen ones. **Output and the verdict file carry aggregates, counts and booleans only**
(holdout ES aggregates too, for F4-P8); per-query holdout ranks are never printed or
written, and dev regressions are named by ID only. One configuration is judged on the
holdout: re-running it to check reproducibility is fine; changing anything afterwards
invalidates the verdict (owner's F4-R8: a failure stops the phase).

Exit codes: 0 pass, 1 the key test failed, 2 usage, 13 an input or hash does not match.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import logging
import os
import sys
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Final, TextIO

from src.errors import (
    ConfigurationError,
    ExternalNetworkAccessError,
    GoldenQueriesError,
    InvalidQueryError,
    LocalStackError,
)
from src.evaluation.relevance import RELEVANCE_RULE, chunk_summary, regressions
from src.evaluation.retrieval import GOLDEN_V2, catalog_from_nodes, golden_sha256, load_golden
from src.logging_config import configure_logging
from src.network_guard import NetworkGuard

logger = logging.getLogger(__name__)

_COMPONENT: Final = "evaluation"
_PROJECT_ROOT: Final = Path(__file__).absolute().parents[2]
RETRIEVAL_DIR: Final = _PROJECT_ROOT / "src" / "retrieval"
DEFAULT_GOLDEN: Final = _PROJECT_ROOT / "eval" / "retrieval_golden_v2.json"
DEFAULT_BASELINE: Final = _PROJECT_ROOT / "eval" / "retrieval_baseline_v2.json"
DEFAULT_FROZEN: Final = _PROJECT_ROOT / "eval" / "retrieval_frozen.json"
DEFAULT_VERDICT: Final = _PROJECT_ROOT / "eval" / "retrieval_verdict.json"
FROZEN_FORMAT: Final = "local-code-rag/retrieval-frozen"
VERDICT_FORMAT: Final = "local-code-rag/retrieval-verdict"
EXIT_PASS: Final = 0
EXIT_FAIL: Final = 1
EXIT_USAGE: Final = 2
EXIT_MISMATCH: Final = 13  # ExitCode.VERIFICATION_FAILED


class InputMismatch(Exception):  # noqa: N818 (internal control flow, never raised out of main)
    """An input or a hash is not the frozen one (exit 13)."""


def code_hashes(directory: Path = RETRIEVAL_DIR) -> dict[str, str]:
    """sha256 of every ``*.py`` under ``directory``, by relative path (sorted)."""
    return {
        path.relative_to(directory).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(directory.rglob("*.py"))
        if "__pycache__" not in path.parts
    }


def effective_settings() -> dict[str, object]:
    """What decides the ranking besides the code: mode, depths, fusion, reranker, embedder."""
    from src import config
    from src.retrieval.retriever import RetrievalSettings

    configured = RetrievalSettings.from_config()
    return {
        "mode": configured.mode.value,
        "top_n": configured.top_n,
        "branch_top_k": configured.branch_top_k,
        "rrf_k": configured.rrf_k,
        "rrf_weights": dict(configured.weights),
        "rerank_model": config.RERANK_MODEL,
        "rerank_revision": config.RERANK_REVISION,
        "rerank_files": {f.path: f.sha256 for f in config.RERANK_FILES},
        "rerank_max_length": config.RERANK_MAX_LENGTH,
        "embedding_model": config.EMBEDDING_MODEL,
        "relevance_rule": RELEVANCE_RULE,
    }


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze_record(baseline_path: Path, golden_path: Path) -> dict[str, object]:
    return {
        "format": FROZEN_FORMAT,
        "version": 1,
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "settings": effective_settings(),
        "code_sha256": code_hashes(),
        "baseline_sha256": _sha256_file(baseline_path),
        "golden_sha256": golden_sha256(golden_path.read_bytes()),
    }


def check_frozen(
    frozen: Mapping[str, object], baseline_path: Path, golden_bytes: bytes
) -> dict[str, bool]:
    """Every precondition, as named booleans (all must be True)."""
    return {
        "settings_are_frozen": frozen.get("settings") == effective_settings(),
        "code_is_frozen": frozen.get("code_sha256") == code_hashes(),
        "baseline_is_frozen": frozen.get("baseline_sha256") == _sha256_file(baseline_path),
        "golden_is_frozen": frozen.get("golden_sha256") == golden_sha256(golden_bytes),
    }


def _baseline_ranks(baseline: Mapping[str, object]) -> dict[str, tuple[str, int | None]]:
    """query ID -> (split, chunk rank), from the baseline (kept in memory, never printed)."""
    ranks = baseline.get("ranks")
    if not isinstance(ranks, dict):
        raise InputMismatch("the baseline has no per-query ranks")
    out: dict[str, tuple[str, int | None]] = {}
    for query_id, entry in ranks.items():
        if not isinstance(entry, dict) or entry.get("split") not in ("dev", "holdout"):
            raise InputMismatch("the baseline has a malformed rank entry")
        chunk = entry.get("chunk")
        out[str(query_id)] = (str(entry["split"]), chunk if isinstance(chunk, int) else None)
    return out


def judge(
    baseline_ranks: Mapping[str, tuple[str, int | None]],
    candidate_ranks: Mapping[str, int | None],
    identifiers: frozenset[str],
    spanish: frozenset[str],
) -> dict[str, object]:
    """The F4-P2 verdict from ranks alone (pure; aggregates and counts only)."""
    vector = {query_id: rank for query_id, (_, rank) in baseline_ranks.items()}
    found = regressions(vector, candidate_ranks, identifiers)
    holdout = sorted(q for q, (split, _) in baseline_ranks.items() if split == "holdout")
    dev_regressions = sorted(r.query_id for r in found if baseline_ranks[r.query_id][0] == "dev")
    holdout_regressions = sum(1 for r in found if baseline_ranks[r.query_id][0] == "holdout")

    def summary(source: Mapping[str, int | None], ids: Sequence[str]) -> dict[str, float | int]:
        return chunk_summary([source[q] for q in ids])

    before = summary(vector, holdout)
    after = summary(candidate_ranks, holdout)
    es = [q for q in holdout if q in spanish]
    hit_ge = after["chunk_hit@5"] >= before["chunk_hit@5"]
    mrr_ge = after["chunk_mrr@5"] >= before["chunk_mrr@5"]
    strictly = after["chunk_hit@5"] > before["chunk_hit@5"] or (
        after["chunk_mrr@5"] > before["chunk_mrr@5"]
    )
    passed = not found and hit_ge and mrr_ge and strictly
    return {
        "passed": passed,
        "no_regressions": not found,
        "regressions": {
            "total": len(found),
            "dev": len(dev_regressions),
            "dev_ids": dev_regressions,
            "holdout": holdout_regressions,
        },
        "holdout_hit5_ge": hit_ge,
        "holdout_mrr5_ge": mrr_ge,
        "holdout_strictly_better_on_one": strictly,
        "holdout": {"vector": before, "candidate": after},
        "holdout_es": {"vector": summary(vector, es), "candidate": summary(candidate_ranks, es)},
        "all": {
            "vector": summary(vector, sorted(vector)),
            "candidate": summary(candidate_ranks, sorted(vector)),
        },
    }


# --- CLI ---------------------------------------------------------------------------------------


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.evaluation.key_test",
        description="The F4-P2 key test: the frozen retrieval configuration against the "
        "vector baseline v2 (aggregates, counts and booleans only).",
    )
    parser.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--frozen", type=Path, default=DEFAULT_FROZEN)
    parser.add_argument("--out", type=Path, default=DEFAULT_VERDICT, help="the verdict record")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing record")
    parser.add_argument("--freeze", action="store_true", help="write the frozen record only")
    parser.add_argument("--repo", type=Path, help="repository root (default: REPO_PATH)")
    parser.add_argument(
        "--rules-file", type=Path, help="ingestion rules (default: INGEST_IGNORE_FILE)"
    )
    return parser


def _fail(out: TextIO, code: int, reason: str) -> int:
    logger.error("key_test.failed", extra={"component": _COMPONENT, "exit_code": code})
    out.write(f"[FAIL] key test: {reason}\nRESULT: FAIL (exit {code})\n")
    return code


def _write_new(path: Path, record: Mapping[str, object], overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise InputMismatch(f"{path.name} exists; pass --overwrite to replace it")
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def render(verdict: Mapping[str, object], checks: Mapping[str, bool]) -> str:
    lines = [f"preconditions: {dict(checks)}"]
    regs = verdict["regressions"]
    lines.append(f"regressions (all 56): {regs}")
    for key in ("holdout", "holdout_es", "all"):
        block = verdict[key]
        assert isinstance(block, dict)  # noqa: S101 (built by judge())
        for side in ("vector", "candidate"):
            s = block[side]
            lines.append(
                f"{key:<10} {side:<9} n={s['n']} hit@1 {s['chunk_hit@1']} hit@5 "
                f"{s['chunk_hit@5']} mrr@5 {s['chunk_mrr@5']}"
            )
    lines.append(
        f"holdout hit@5 >= {verdict['holdout_hit5_ge']}; mrr@5 >= {verdict['holdout_mrr5_ge']}; "
        f"strictly better on one {verdict['holdout_strictly_better_on_one']}; "
        f"no regressions {verdict['no_regressions']}"
    )
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None, *, stdout: TextIO | None = None) -> int:
    """CLI entry point; returns the process exit code (see the module docstring)."""
    os.environ["ORT_DISABLE_TELEMETRY"] = "1"  # before anything could import onnxruntime
    args = _parser().parse_args(argv)
    configure_logging()
    out = stdout if stdout is not None else sys.stdout
    try:
        golden_bytes = args.golden.read_bytes()
        baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        return _fail(out, EXIT_MISMATCH, f"cannot read an input ({type(error).__name__})")
    try:
        if args.freeze:
            _write_new(args.frozen, freeze_record(args.baseline, args.golden), args.overwrite)
            out.write(f"frozen: {args.frozen.name}\nRESULT: OK\n")
            return EXIT_PASS
        frozen = json.loads(args.frozen.read_text(encoding="utf-8"))
        checks = check_frozen(frozen, args.baseline, golden_bytes)
        if not all(checks.values()):
            raise InputMismatch(f"not the frozen configuration: {checks}")
        expected_ranks = _baseline_ranks(baseline)
    except InputMismatch as error:
        return _fail(out, EXIT_MISMATCH, str(error))
    except (OSError, ValueError) as error:
        return _fail(out, EXIT_MISMATCH, f"cannot read the frozen record ({type(error).__name__})")
    from src.evaluation.retrieval import PipelineRetriever, evaluate
    from src.indexing.build_index import ExitCode, exit_code_for, load_index_with_report
    from src.ingestion.chunker import chunk_documents
    from src.ingestion.loader import load_repository
    from src.retrieval.retriever import RetrievalSettings, build_retriever

    try:
        config = importlib.import_module("src.config")
        repo: Path = args.repo if args.repo is not None else config.REPO_PATH
        rules_file: Path = (
            args.rules_file if args.rules_file is not None else config.INGEST_IGNORE_FILE
        )
        allowed: frozenset[str] = config.LOCAL_ALLOWED_HOSTS
        settings = RetrievalSettings.from_config()
    except ConfigurationError as error:
        return _fail(out, int(ExitCode.CONFIGURATION), str(error))
    with NetworkGuard(allowed_hosts=allowed) as guard:
        try:
            nodes = chunk_documents(load_repository(repo, rules_file=rules_file))
            languages = {str(n.metadata["file_path"]): str(n.metadata["language"]) for n in nodes}
            version, queries = load_golden(
                golden_bytes, known_files=languages.keys(), catalog=catalog_from_nodes(nodes)
            )
            if version != GOLDEN_V2:
                raise GoldenQueriesError("the key test needs the version 2 golden file")
            loaded = load_index_with_report(nodes, repo_path=repo)
            try:
                index_info = baseline.get("index")
                same_index = (
                    isinstance(index_info, dict)
                    and index_info.get("node_digest") == loaded.manifest.node_digest
                    and baseline.get("corpus_head") == loaded.manifest.repo.head
                )
                if not same_index or {q.id for q in queries} != set(expected_ranks):
                    return _fail(out, EXIT_MISMATCH, "the index, corpus or queries differ")
                pipeline = build_retriever(
                    loaded.index, nodes, node_digest=loaded.manifest.node_digest, settings=settings
                )
                result = evaluate(queries, PipelineRetriever(pipeline, settings.mode), languages)
            finally:
                loaded.close()
        except (GoldenQueriesError, InvalidQueryError) as error:
            return _fail(out, EXIT_USAGE, str(error))
        except LocalStackError as error:
            return _fail(out, int(exit_code_for(error)), str(error))
    if guard.violations:
        first = guard.violations[0]
        blocked = ExternalNetworkAccessError(first.operation, first.destination)
        return _fail(out, int(ExitCode.EXTERNAL_NETWORK), str(blocked))
    verdict = judge(
        expected_ranks,
        result.chunk_ranks(),
        frozenset(q.id for q in queries if q.kind == "identifier"),
        frozenset(q.id for q in queries if q.lang == "es"),
    )
    record = {
        "format": VERDICT_FORMAT,
        "version": 1,
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "mode": settings.mode.value,
        "preconditions": checks,
        "frozen_sha256": _sha256_file(args.frozen),
        "baseline_sha256": _sha256_file(args.baseline),
        "golden_sha256": golden_sha256(golden_bytes),
        "index": {
            "generation": loaded.manifest.generation,
            "node_digest": loaded.manifest.node_digest,
        },
        "corpus_head": loaded.manifest.repo.head,
        "verdict": verdict,
    }
    try:
        _write_new(args.out, record, args.overwrite)
    except InputMismatch as error:
        return _fail(out, EXIT_USAGE, str(error))
    out.write(render(verdict, checks))
    if not verdict["passed"]:
        return _fail(out, EXIT_FAIL, "F4-P2 not met (see above)")
    out.write("RESULT: OK (F4-P2 met)\n")
    return EXIT_PASS


if __name__ == "__main__":
    raise SystemExit(main())

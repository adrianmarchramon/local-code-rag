"""Phase 4, Step 6: the retrieval CLI (owner's F4-R7), ``python -m src.retrieval.cli``.

Also ``python -m src.retrieval.retriever`` and ``make retrieve``. It loads the verified
index with the repository's current nodes (drift is checked; it never re-indexes), builds
the retriever once for the chosen mode and runs one query under the network guard. Output:
rank, path, lines, symbol, the public score (``-`` without a reranker) and the rank in each
branch; the code only with ``--show``, with control characters escaped. The query text is
never printed or logged. Exit codes are the documented ones (``ExitCode``): 2 for usage and
filter errors, 35 for a mismatched index, 36 without reranker weights.
"""

from __future__ import annotations

import argparse
import importlib
import json
import logging
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Final, TextIO

from src.errors import (
    ConfigurationError,
    ExternalNetworkAccessError,
    InvalidQueryError,
    LocalStackError,
)
from src.logging_config import configure_logging
from src.network_guard import NetworkGuard

if TYPE_CHECKING:
    from src.retrieval.retriever import RetrievalReport

logger = logging.getLogger(__name__)
_COMPONENT: Final = "retrieval"
USAGE_ERROR: Final = 2
# The same names as src.config.RETRIEVAL_MODES (a test keeps them equal); literal here so
# that --help works even when the environment is misconfigured.
MODES: Final = (
    "vector",
    "bm25",
    "hybrid",
    "vector_rerank",
    "hybrid_rerank",
    "vector_rerank_vote",
    "hybrid_rerank_vote",
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.retrieval.cli",
        description="Retrieve the chunks that answer a question (no re-indexing; code only "
        "with --show).",
    )
    parser.add_argument("query", help="the question, or - to read it from stdin")
    parser.add_argument("--mode", choices=MODES, help="default: RETRIEVAL_MODE")
    parser.add_argument("--language", help="only chunks of this language label")
    parser.add_argument("--file", help="only this repository-relative file")
    parser.add_argument("--directory", help="only this directory and its subdirectories")
    parser.add_argument("--top-n", type=int, help="results (default: RERANK_TOP_N)")
    parser.add_argument("--repo", type=Path, help="repository root (default: REPO_PATH)")
    parser.add_argument(
        "--rules-file", type=Path, help="ingestion rules (default: INGEST_IGNORE_FILE)"
    )
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--json", action="store_true", help="print the results as JSON")
    output.add_argument("--show", action="store_true", help="also print each chunk's code")
    return parser


def _fail(out: TextIO, code: int, name: str, error: Exception | str) -> int:
    logger.error(
        "retrieve.failed",
        extra={"component": _COMPONENT, "exit_code": code, "error_type": type(error).__name__},
    )
    out.write(f"[FAIL] retrieve: {error}\n")
    out.write(f"RESULT: FAIL (exit {code} {name})\n")
    return code


def _value(value: float | None, digits: int) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def _rank(value: int | None) -> str:
    return "-" if value is None else str(value)


def render(report: RetrievalReport, *, show: bool) -> str:
    """One line per item; the code (sanitized) after it with ``--show``."""
    from src.indexing.search import sanitize

    lines = []
    for item in report.items:
        metadata = item.node.metadata
        lines.append(
            f"{item.rank:>3}  score {_value(item.score, 4)}  "
            f"vec {_rank(item.vector_rank):>2} bm25 {_rank(item.bm25_rank):>2}  "
            f"{metadata['file_path']}:{metadata['start_line']}-{metadata['end_line']}  "
            f"{metadata.get('symbol') or '-'}"
        )
        if show:
            lines.append(sanitize(item.node.get_content()))
            lines.append("")
    return "\n".join(lines) + ("\n" if lines else "")


def as_json(report: RetrievalReport) -> str:
    """Locations, scores and per-branch ranks; never the code (``--json`` excludes ``--show``)."""
    items = []
    for item in report.items:
        metadata = item.node.metadata
        entry: dict[str, object] = {
            "rank": item.rank,
            "file_path": metadata["file_path"],
            "symbol": metadata.get("symbol"),
            "start_line": metadata["start_line"],
            "end_line": metadata["end_line"],
            "language": metadata["language"],
            "score": item.score,
            "logit": item.logit,
            "truncated": item.truncated,
            "vector_rank": item.vector_rank,
            "bm25_rank": item.bm25_rank,
            "fused_score": item.fused_score,
            "cosine": item.cosine,
            "bm25_score": item.bm25_score,
            "node_id": item.node_id,
        }
        items.append(entry)
    body = {
        "mode": report.mode.value,
        "filters": list(report.filters),
        "candidates": report.candidates,
        "items": items,
    }
    return json.dumps(body, indent=2, ensure_ascii=False) + "\n"


def main(
    argv: Sequence[str] | None = None, *, stdout: TextIO | None = None, stdin: TextIO | None = None
) -> int:
    """CLI entry point; returns the process exit code."""
    os.environ["ORT_DISABLE_TELEMETRY"] = "1"  # before anything could import onnxruntime
    args = _parser().parse_args(argv)
    configure_logging()
    out = stdout if stdout is not None else sys.stdout
    query: str = (
        (stdin if stdin is not None else sys.stdin).read() if args.query == "-" else args.query
    )
    if not query.strip():
        return _fail(out, USAGE_ERROR, "USAGE", "The query is empty.")
    if args.top_n is not None and args.top_n < 1:
        return _fail(out, USAGE_ERROR, "USAGE", f"--top-n must be >= 1, got {args.top_n}.")
    from src.indexing.build_index import ExitCode, exit_code_for, load_index_with_report
    from src.ingestion.chunker import chunk_documents
    from src.ingestion.loader import load_repository
    from src.retrieval.filters import RetrievalFilter
    from src.retrieval.retriever import Mode, RetrievalSettings, build_retriever

    try:
        config = importlib.import_module("src.config")
        repo: Path = args.repo if args.repo is not None else config.REPO_PATH
        rules_file: Path = (
            args.rules_file if args.rules_file is not None else config.INGEST_IGNORE_FILE
        )
        allowed: frozenset[str] = config.LOCAL_ALLOWED_HOSTS
        configured = RetrievalSettings.from_config()
    except ConfigurationError as error:
        return _fail(out, ExitCode.CONFIGURATION, ExitCode.CONFIGURATION.name, error)
    mode = configured.mode if args.mode is None else Mode(args.mode)
    settings = RetrievalSettings(
        mode, configured.top_n, configured.branch_top_k, configured.rrf_k, configured.weights
    )
    filters = RetrievalFilter(file_path=args.file, directory=args.directory)
    with NetworkGuard(allowed_hosts=allowed) as guard:
        try:
            nodes = chunk_documents(load_repository(repo, rules_file=rules_file))
            loaded = load_index_with_report(nodes, repo_path=repo)
            try:
                pipeline = build_retriever(
                    loaded.index, nodes, node_digest=loaded.manifest.node_digest, settings=settings
                )
                report = pipeline.run(
                    query, language=args.language, filters=filters, top_n=args.top_n
                )
            finally:
                loaded.close()
        except InvalidQueryError as error:
            return _fail(out, USAGE_ERROR, "USAGE", error)
        except LocalStackError as error:
            code = exit_code_for(error)
            return _fail(out, int(code), code.name, error)
    if guard.violations:
        first = guard.violations[0]
        blocked = ExternalNetworkAccessError(first.operation, first.destination)
        return _fail(out, ExitCode.EXTERNAL_NETWORK, ExitCode.EXTERNAL_NETWORK.name, blocked)
    if args.json:
        out.write(as_json(report))
    else:
        out.write(render(report, show=args.show))
        out.write(
            f"RESULT: OK ({len(report.items)} results; mode {report.mode.value}; "
            f"generation {loaded.generation})\n"
        )
    return int(ExitCode.OK)


if __name__ == "__main__":
    raise SystemExit(main())

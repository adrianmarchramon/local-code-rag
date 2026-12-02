"""Phase 5, Steps 6-7 (B3): the answer CLI, ``python -m src.generation.cli``.

Also ``python -m src.generation.answer`` and ``make ask`` (the question by stdin only). It
loads the verified index with the repository's current nodes (drift checked: a stale index
is exit 35; it never re-indexes) and answers one question under the network guard.

Start-up, failing fast: arguments → the question (argument, or ``-`` for stdin; on a
terminal it is asked for) and its own rules (empty is 2, too long is 41) before anything is
loaded → logging to stderr → :func:`src.settings.configure_local_models` → the guard →
nodes → index → answer → ``close()``.

stdout carries the answer as it streams, every piece with control characters escaped, then
the footer and a ``RESULT:`` line; stderr carries a notice that it takes minutes and the JSON
logs. Every run logs the corpus HEAD, the node digest, the index generation and the
retrieval mode (``generation.run``); never the question or the answer.

``--show-prompt`` is a dry run (owner's choice): it retrieves, builds and prints the prompt
(system and user, escaped) and exits without calling the model; nothing is written to disk.

Exit codes are ``ExitCode``'s (``[FAIL] …`` and ``RESULT: FAIL (exit N NAME)``): 2 usage and
filters, 10-14, 20-21, 30-38, 40 deadline (a partial answer is marked INCOMPLETE), 41 context,
42 invalid response, and 130 when interrupted with Ctrl+C (the stream is closed and the
partial answer marked INCOMPLETE).
"""

from __future__ import annotations

import argparse
import importlib
import logging
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Final, TextIO

from src.errors import (
    ConfigurationError,
    ContextBudgetError,
    ExternalNetworkAccessError,
    InvalidQueryError,
    LocalStackError,
)
from src.logging_config import configure_logging
from src.network_guard import NetworkGuard

if TYPE_CHECKING:
    from src.generation.answer import Answer
    from src.generation.types import (
        AnswerMode,
        GenerationSettings,
        LocalLLM,
        Prompt,
        TokenCallback,
    )

logger = logging.getLogger(__name__)
_COMPONENT: Final = "generation"
USAGE_ERROR: Final = 2
INTERRUPTED: Final = 130  # the shell's convention for SIGINT (128 + 2)
SLOW_NOTICE: Final = (
    "Answering locally: retrieval, then generation on this machine. On a CPU this can take "
    "several minutes.\n"
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.generation.cli",
        description="Answer a question about the indexed code, with citations (local model; "
        "never re-indexes).",
    )
    parser.add_argument("question", help="the question, or - to read it from stdin")
    parser.add_argument(
        "--mode",
        choices=("explain", "code"),
        default="explain",
        help="the answer mode: explain the code, or write code in its style (default: explain)",
    )
    parser.add_argument("--language", help="only chunks of this language label")
    parser.add_argument("--file", help="only this repository-relative file")
    parser.add_argument("--directory", help="only this directory and its subdirectories")
    parser.add_argument(
        "--show-prompt",
        action="store_true",
        help="dry run: print the prompt that would be sent and exit without calling the model",
    )
    parser.add_argument("--repo", type=Path, help="repository root (default: REPO_PATH)")
    parser.add_argument(
        "--rules-file", type=Path, help="ingestion rules (default: INGEST_IGNORE_FILE)"
    )
    return parser


def _fail(out: TextIO, code: int, name: str, error: Exception | str) -> int:
    logger.error(
        "generation.cli_failed",
        extra={"component": _COMPONENT, "exit_code": code, "error_type": type(error).__name__},
    )
    out.write(f"[FAIL] ask: {error}\n")
    out.write(f"RESULT: FAIL (exit {code} {name})\n")
    return code


def _read_question(argument: str, source: TextIO, err: TextIO) -> str:
    if argument != "-":
        return argument
    if source.isatty():
        err.write("Question (one line): ")
        err.flush()
        return source.readline().rstrip("\r\n")
    return source.read().rstrip("\r\n")


def render_prompt(prompt: Prompt) -> str:
    """The dry run's output: a summary, then system and user with control characters escaped."""
    from src.indexing.search import sanitize

    summary = (
        f"mode {prompt.mode.value}; snippets {len(prompt.snippets)}; omitted "
        f"{len(prompt.omitted)}; estimated snippet tokens {prompt.estimated_tokens}; "
        f"neutralized special tokens {prompt.neutralized}"
    )
    return (
        f"=== prompt ({summary}) ===\n=== system ===\n{sanitize(prompt.system)}\n"
        f"=== user ===\n{sanitize(prompt.user)}=== end of prompt (the model was not called) ===\n"
    )


def main(
    argv: Sequence[str] | None = None,
    *,
    stdout: TextIO | None = None,
    stdin: TextIO | None = None,
    stderr: TextIO | None = None,
    llm: LocalLLM | None = None,
) -> int:
    """CLI entry point; returns the process exit code (``llm`` is injected by tests)."""
    os.environ["ORT_DISABLE_TELEMETRY"] = "1"  # before anything could import onnxruntime
    args = _parser().parse_args(argv)
    out = stdout if stdout is not None else sys.stdout
    err = stderr if stderr is not None else sys.stderr
    question = _read_question(args.question, stdin if stdin is not None else sys.stdin, err)
    from src.generation.prompt import check_question
    from src.generation.types import AnswerMode, GenerationSettings
    from src.indexing.build_index import ExitCode, exit_code_for

    try:
        settings = GenerationSettings.from_config()
        check_question(question, settings)  # fail fast: nothing is loaded yet
    except ConfigurationError as error:
        return _fail(out, ExitCode.CONFIGURATION, ExitCode.CONFIGURATION.name, error)
    except InvalidQueryError as error:
        return _fail(out, USAGE_ERROR, "USAGE", error)
    except ContextBudgetError as error:
        return _fail(out, ExitCode.CONTEXT_BUDGET, ExitCode.CONTEXT_BUDGET.name, error)
    configure_logging()
    from src.settings import configure_local_models

    configure_local_models()
    try:
        config = importlib.import_module("src.config")
        repo: Path = args.repo if args.repo is not None else config.REPO_PATH
        rules_file: Path = (
            args.rules_file if args.rules_file is not None else config.INGEST_IGNORE_FILE
        )
        allowed: frozenset[str] = config.LOCAL_ALLOWED_HOSTS
    except ConfigurationError as error:
        return _fail(out, ExitCode.CONFIGURATION, ExitCode.CONFIGURATION.name, error)
    mode = AnswerMode(args.mode)
    if not args.show_prompt:
        err.write(SLOW_NOTICE)
        err.flush()
    streamed: list[bool] = []

    def on_token(piece: str) -> None:
        from src.indexing.search import sanitize

        streamed.append(True)
        out.write(sanitize(piece))
        out.flush()

    answer: Answer | None = None
    with NetworkGuard(allowed_hosts=allowed) as guard:
        try:
            answer = _run(args, question, mode, settings, repo, rules_file, out, llm, on_token)
        except KeyboardInterrupt:
            if streamed:
                out.write("\n[INCOMPLETE] Interrupted: the answer above is partial.\n")
            return _fail(out, INTERRUPTED, "INTERRUPTED", "interrupted (Ctrl+C)")
        except InvalidQueryError as error:
            return _fail(out, USAGE_ERROR, "USAGE", error)
        except LocalStackError as error:
            code = exit_code_for(error)
            if streamed:
                out.write("\n[INCOMPLETE] The answer above is partial and must not be used.\n")
            return _fail(out, int(code), code.name, error)
    if guard.violations:
        first = guard.violations[0]
        blocked = ExternalNetworkAccessError(first.operation, first.destination)
        return _fail(out, ExitCode.EXTERNAL_NETWORK, ExitCode.EXTERNAL_NETWORK.name, blocked)
    if answer is None:  # --show-prompt
        out.write("RESULT: OK (dry run; the model was not called)\n")
    else:
        out.write(
            f"RESULT: OK ({answer.status.value}; {len(answer.sources)} sources; mode "
            f"{answer.mode.value}; retrieval {answer.retrieval_mode})\n"
        )
    return int(ExitCode.OK)


def _run(
    args: argparse.Namespace,
    question: str,
    mode: AnswerMode,
    settings: GenerationSettings,
    repo: Path,
    rules_file: Path,
    out: TextIO,
    llm: LocalLLM | None,
    on_token: TokenCallback,
) -> Answer | None:
    """Load, then answer (or print the prompt); the index is closed on every path."""
    from src.generation.answer import answer_question
    from src.generation.prompt import build_prompt
    from src.indexing.build_index import load_index_with_report
    from src.ingestion.chunker import chunk_documents
    from src.ingestion.loader import load_repository
    from src.retrieval.filters import RetrievalFilter
    from src.retrieval.retriever import RetrievalSettings, retrieve_with_report

    filters = RetrievalFilter(file_path=args.file, directory=args.directory)
    nodes = chunk_documents(load_repository(repo, rules_file=rules_file))
    loaded = load_index_with_report(nodes, repo_path=repo)
    try:
        logger.info(
            "generation.run",
            extra={
                "component": _COMPONENT,
                "corpus_head": loaded.manifest.repo.head,
                "node_digest": loaded.manifest.node_digest,
                "index_generation": loaded.generation,
                "retrieval_mode": RetrievalSettings.from_config().mode.value,
                "mode": mode.value,
                "dry_run": bool(args.show_prompt),
            },
        )
        if args.show_prompt:
            report = retrieve_with_report(
                loaded.index, nodes, question, args.language, filters=filters
            )
            retrieved = report.nodes_with_scores()
            if not retrieved:
                out.write("No snippet was retrieved: the answer would be a fixed abstention.\n")
            else:
                prompt = build_prompt(question, retrieved, mode=mode, settings=settings)
                out.write(render_prompt(prompt))
            return None
        return answer_question(
            loaded.index,
            nodes,
            question,
            args.language,
            filters=filters,
            mode=mode,
            llm=llm,
            settings=settings,
            on_token=on_token,
        )
    finally:
        loaded.close()


if __name__ == "__main__":
    raise SystemExit(main())

"""Phase 5, Step 8 (B1): the owner's generation questions (owner's P10, D12), parsed and checked.

The owner writes ``eval/generation_golden.json`` (local, git-ignored) in the format of
``docs/decisions.md`` 17.9 and ``eval/generation_golden.example.json``. Nothing here prints
or logs a question: errors name the query ID (or its position) and the field, and
``--check-only`` prints counts and the file's sha256 only.

* :func:`parse_generation_golden` is pure, bytes in and frozen dataclasses out: the format
  and version, exact keys (``notes`` optional), IDs shared with the retrieval golden files,
  the enums, the 17.9 rules, the question rules of :func:`src.generation.prompt.check_question`
  and the placeholder rule of :func:`src.evaluation.retrieval.is_placeholder`.
* :func:`quota_report` applies the owner's Gate 1 quotas: at least 6 ``no_answer``; a
  holdout of ``ceil(n/3)`` plus or minus one, with at least 2 ``no_answer`` and every kind;
  both languages in both splits.
* :func:`repository_problems` checks the file against the repository: ``corpus_commit`` is
  its HEAD and every expected file has chunks.
* ``python -m src.evaluation.generation_golden --check-only`` (``make generation-check``):
  offline and read-only (no index, no Ollama). Exit 0 valid, 2 invalid; it never skips.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import logging
import math
import os
import re
import sys
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final, TextIO

from src.errors import (
    ConfigurationError,
    ContextBudgetError,
    ExternalNetworkAccessError,
    GoldenQueriesError,
    InvalidQueryError,
    LocalStackError,
)
from src.evaluation.retrieval import is_placeholder, is_valid_id
from src.generation.prompt import check_question
from src.generation.types import AnswerMode, GenerationSettings
from src.logging_config import configure_logging
from src.network_guard import NetworkGuard

logger = logging.getLogger(__name__)

_COMPONENT: Final = "evaluation"
_PROJECT_ROOT: Final = Path(__file__).absolute().parents[2]
DEFAULT_GOLDEN: Final = _PROJECT_ROOT / "eval" / "generation_golden.json"
FORMAT: Final = "local-code-rag/generation-golden"
VERSION: Final = 1
SPLITS: Final = ("dev", "holdout")
LANGS: Final = ("en", "es")
KINDS: Final = ("explain", "identifier", "code", "no_answer")
NO_ANSWER: Final = "no_answer"
MIN_NO_ANSWER: Final = 6
MIN_HOLDOUT_NO_ANSWER: Final = 2
_DOCUMENT_KEYS: Final = frozenset({"version", "format", "corpus_commit", "queries"})
_REQUIRED: Final = frozenset(
    {"id", "split", "lang", "kind", "mode", "query", "expect_abstention", "expected_files"}
)
_OPTIONAL: Final = frozenset({"notes"})
_SHA_RE: Final = re.compile(r"[0-9a-f]{40}")
USAGE_ERROR: Final = 2


@dataclass(frozen=True, slots=True)
class GenerationQuestion:
    """One of the owner's questions; the text and the notes never reach a ``repr``."""

    id: str
    split: str
    lang: str
    kind: str
    mode: AnswerMode
    query: str = field(repr=False)
    expect_abstention: bool
    expected_files: tuple[str, ...]
    notes: str | None = field(default=None, repr=False)

    @property
    def answerable(self) -> bool:
        return self.kind != NO_ANSWER


@dataclass(frozen=True, slots=True)
class GenerationGolden:
    """The parsed file: its corpus commit, its questions in file order and its sha256."""

    corpus_commit: str
    questions: tuple[GenerationQuestion, ...]
    sha256: str

    def in_split(self, split: str) -> tuple[GenerationQuestion, ...]:
        """``dev``, ``holdout`` or ``all``."""
        if split == "all":
            return self.questions
        return tuple(q for q in self.questions if q.split == split)


def golden_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _where(position: int, raw: object) -> str:
    if isinstance(raw, dict) and is_valid_id(raw.get("id")):
        return f"query {raw['id']!r}"
    return f"query #{position + 1}"


def _decode(data: bytes) -> Mapping[str, object]:
    try:
        document: object = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise GoldenQueriesError(
            f"the generation golden file is not UTF-8 JSON ({type(exc).__name__})"
        ) from None
    if not isinstance(document, dict) or set(document) != _DOCUMENT_KEYS:
        raise GoldenQueriesError(
            f"the generation golden file must be an object with keys {sorted(_DOCUMENT_KEYS)}"
        )
    if document["version"] != VERSION or isinstance(document["version"], bool):
        raise GoldenQueriesError(f"version must be {VERSION}")
    if document["format"] != FORMAT:
        raise GoldenQueriesError(f"format must be {FORMAT!r}")
    commit = document["corpus_commit"]
    if not isinstance(commit, str) or not _SHA_RE.fullmatch(commit):
        raise GoldenQueriesError("corpus_commit must be a 40-character lowercase hex SHA")
    return document


def _is_relative_posix(path: str) -> bool:
    if not path or path.startswith("/") or "\\" in path:
        return False
    return all(segment not in ("", ".", "..") for segment in path.split("/"))


def _text(where: str, key: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise GoldenQueriesError(f"{where}: {key} must be a non-empty string")
    if is_placeholder(value):
        raise GoldenQueriesError(f"{where}: {key} looks like a template placeholder")
    return value


def _files(where: str, raw: object) -> tuple[str, ...]:
    if not isinstance(raw, list) or not all(isinstance(f, str) for f in raw):
        raise GoldenQueriesError(f"{where}: expected_files must be a list of paths")
    if len(set(raw)) != len(raw):
        raise GoldenQueriesError(f"{where}: expected_files has a repeated path")
    for index, path in enumerate(raw):
        if not _is_relative_posix(path) or is_placeholder(path):
            raise GoldenQueriesError(
                f"{where}: expected_files[{index}] must be a repository-relative POSIX path"
            )
    return tuple(raw)


def _question(position: int, raw: object, settings: GenerationSettings) -> GenerationQuestion:
    where = _where(position, raw)
    if not isinstance(raw, dict):
        raise GoldenQueriesError(f"{where}: must be an object")
    unknown = sorted(set(raw) - _REQUIRED - _OPTIONAL)
    missing = sorted(_REQUIRED - set(raw))
    if unknown or missing:
        raise GoldenQueriesError(f"{where}: unknown keys {unknown}, missing keys {missing}")
    if not is_valid_id(raw["id"]):
        raise GoldenQueriesError(f"{where}: id must match [A-Za-z0-9][A-Za-z0-9_.-]{{0,63}}")
    for key, allowed in (("split", SPLITS), ("lang", LANGS), ("kind", KINDS)):
        if raw[key] not in allowed:
            raise GoldenQueriesError(f"{where}: {key} must be one of {list(allowed)}")
    if raw["mode"] not in {m.value for m in AnswerMode}:
        raise GoldenQueriesError(f"{where}: mode must be one of {[m.value for m in AnswerMode]}")
    query = _text(where, "query", raw["query"])
    try:
        check_question(query, settings)
    except (InvalidQueryError, ContextBudgetError):
        raise GoldenQueriesError(
            f"{where}: query is longer than MAX_QUESTION_CHARS ({settings.max_question_chars})"
        ) from None
    notes = raw.get("notes")
    if notes is not None:
        notes = _text(where, "notes", notes)
    abstain = raw["expect_abstention"]
    if not isinstance(abstain, bool):
        raise GoldenQueriesError(f"{where}: expect_abstention must be true or false")
    if abstain is not (raw["kind"] == NO_ANSWER):
        raise GoldenQueriesError(f"{where}: expect_abstention must be true exactly for no_answer")
    files = _files(where, raw["expected_files"])
    if bool(files) is (raw["kind"] == NO_ANSWER):
        raise GoldenQueriesError(
            f"{where}: expected_files must be empty for no_answer and non-empty otherwise"
        )
    if raw["kind"] == "code" and raw["mode"] != AnswerMode.CODE.value:
        raise GoldenQueriesError(f"{where}: kind code needs mode code")
    return GenerationQuestion(
        id=raw["id"],
        split=raw["split"],
        lang=raw["lang"],
        kind=raw["kind"],
        mode=AnswerMode(raw["mode"]),
        query=query,
        expect_abstention=abstain,
        expected_files=files,
        notes=notes,
    )


def parse_generation_golden(data: bytes, *, settings: GenerationSettings) -> GenerationGolden:
    """Strictly parse the owner's file; :class:`GoldenQueriesError` names ID and field only."""
    document = _decode(data)
    raw_queries = document["queries"]
    if not isinstance(raw_queries, list) or not raw_queries:
        raise GoldenQueriesError("queries must be a non-empty list")
    questions: list[GenerationQuestion] = []
    seen: set[str] = set()
    for position, raw in enumerate(raw_queries):
        question = _question(position, raw, settings)
        if question.id in seen:
            raise GoldenQueriesError(f"{_where(position, raw)}: id is repeated")
        seen.add(question.id)
        questions.append(question)
    return GenerationGolden(str(document["corpus_commit"]), tuple(questions), golden_sha256(data))


def quota_report(golden: GenerationGolden) -> tuple[list[str], bool]:
    """Counts only (never text): the owner's Gate 1 quotas and a split x lang x kind table."""
    questions = golden.questions
    dev, holdout = golden.in_split("dev"), golden.in_split("holdout")
    target = math.ceil(len(questions) / 3)
    no_answer = sum(1 for q in questions if q.kind == NO_ANSWER)
    held_no_answer = sum(1 for q in holdout if q.kind == NO_ANSWER)
    held_kinds = {q.kind for q in holdout}
    checks = [
        (f"no_answer >= {MIN_NO_ANSWER}", no_answer >= MIN_NO_ANSWER, no_answer),
        (
            f"holdout within {target - 1}..{target + 1} (ceil(n/3) +- 1)",
            target - 1 <= len(holdout) <= target + 1,
            len(holdout),
        ),
        (
            f"holdout no_answer >= {MIN_HOLDOUT_NO_ANSWER}",
            held_no_answer >= MIN_HOLDOUT_NO_ANSWER,
            held_no_answer,
        ),
        ("holdout covers every kind", held_kinds == set(KINDS), len(held_kinds)),
        ("dev covers both languages", {q.lang for q in dev} == set(LANGS), len(dev)),
        ("holdout covers both languages", {q.lang for q in holdout} == set(LANGS), len(holdout)),
    ]
    lines = [f"questions {len(questions)}: dev {len(dev)}, holdout {len(holdout)}"]
    lines += [f"  [{'OK' if ok else 'NO'}] {name}: {count}" for name, ok, count in checks]
    lines.append("  split    lang  kind        count")
    for split in SPLITS:
        for lang in LANGS:
            for kind in KINDS:
                count = sum(
                    1 for q in questions if (q.split, q.lang, q.kind) == (split, lang, kind)
                )
                lines.append(f"  {split:<9}{lang:<6}{kind:<12}{count}")
    modes = {m.value: sum(1 for q in questions if q.mode is m) for m in AnswerMode}
    lines.append("  modes: " + ", ".join(f"{name} {count}" for name, count in modes.items()))
    return lines, all(ok for _, ok, _ in checks)


def repository_problems(
    golden: GenerationGolden, *, head: str, chunk_files: Collection[str]
) -> list[str]:
    """What the file asks of the repository and does not find (IDs, fields, indexes only)."""
    problems = []
    if golden.corpus_commit != head:
        problems.append("corpus_commit is not the repository's HEAD")
    for question in golden.questions:
        absent = [i for i, path in enumerate(question.expected_files) if path not in chunk_files]
        if absent:
            problems.append(f"query {question.id!r}: expected_files{absent} have no chunks")
    return problems


# --- CLI ---------------------------------------------------------------------------------------


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.evaluation.generation_golden",
        description="Validate the owner's generation questions: counts and sha256 only "
        "(offline; no index, no Ollama). The evaluation is src.evaluation.generation.",
    )
    parser.add_argument("--check-only", action="store_true", help="validate and count")
    parser.add_argument(
        "--golden", type=Path, default=DEFAULT_GOLDEN, help="default: eval/generation_golden.json"
    )
    parser.add_argument("--repo", type=Path, help="repository root (default: REPO_PATH)")
    parser.add_argument(
        "--rules-file", type=Path, help="ingestion rules (default: INGEST_IGNORE_FILE)"
    )
    return parser


def _fail(out: TextIO, code: int, name: str, error: Exception | str) -> int:
    logger.error(
        "generation_golden.failed",
        extra={"component": _COMPONENT, "exit_code": code, "error_type": type(error).__name__},
    )
    out.write(f"[FAIL] generation golden: {error}\n")
    out.write(f"RESULT: FAIL (exit {code} {name})\n")
    return code


def main(argv: Sequence[str] | None = None, *, stdout: TextIO | None = None) -> int:
    """CLI entry point; returns the process exit code."""
    os.environ["ORT_DISABLE_TELEMETRY"] = "1"  # before anything could import onnxruntime
    args = _parser().parse_args(argv)
    configure_logging()
    out = stdout if stdout is not None else sys.stdout
    if not args.check_only:
        return _fail(out, USAGE_ERROR, "USAGE", "only --check-only is available here")
    from src.indexing.build_index import ExitCode, exit_code_for
    from src.ingestion.chunker import chunk_documents
    from src.ingestion.loader import load_repository
    from src.ingestion.repo_head import read_head

    try:
        config = importlib.import_module("src.config")
        repo: Path = args.repo if args.repo is not None else config.REPO_PATH
        rules_file: Path = (
            args.rules_file if args.rules_file is not None else config.INGEST_IGNORE_FILE
        )
        allowed: frozenset[str] = config.LOCAL_ALLOWED_HOSTS
        settings = GenerationSettings.from_config()
    except ConfigurationError as error:
        return _fail(out, ExitCode.CONFIGURATION, ExitCode.CONFIGURATION.name, error)
    try:
        data = args.golden.read_bytes()
    except OSError as error:
        return _fail(
            out, USAGE_ERROR, "USAGE", f"cannot read the golden file ({type(error).__name__})"
        )
    with NetworkGuard(allowed_hosts=allowed) as guard:
        try:
            golden = parse_generation_golden(data, settings=settings)
            nodes = chunk_documents(load_repository(repo, rules_file=rules_file))
            chunk_files = {str(node.metadata["file_path"]) for node in nodes}
            problems = repository_problems(golden, head=read_head(repo), chunk_files=chunk_files)
        except GoldenQueriesError as error:
            return _fail(out, USAGE_ERROR, "USAGE", error)
        except LocalStackError as error:
            code = exit_code_for(error)
            return _fail(out, int(code), code.name, error)
    if guard.violations:
        first = guard.violations[0]
        blocked = ExternalNetworkAccessError(first.operation, first.destination)
        return _fail(out, ExitCode.EXTERNAL_NETWORK, ExitCode.EXTERNAL_NETWORK.name, blocked)
    if problems:
        out.write("".join(f"  {problem}\n" for problem in problems))
        return _fail(out, USAGE_ERROR, "USAGE", "the file does not match the repository (above)")
    lines, quotas_met = quota_report(golden)
    out.write("\n".join(lines) + "\n")
    if not quotas_met:
        return _fail(out, USAGE_ERROR, "USAGE", "the file misses a quota (above)")
    logger.info(
        "generation_golden.checked",
        extra={"component": _COMPONENT, "questions": len(golden.questions)},
    )
    out.write(f"questions sha256 {golden.sha256}\nRESULT: OK (valid; quotas met)\n")
    return int(ExitCode.OK)


if __name__ == "__main__":
    raise SystemExit(main())

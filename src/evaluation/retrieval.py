"""Phase 3, Step 6: retrieval evaluation against the owner's golden queries.

Golden queries (``eval/retrieval_golden.json``, git-ignored: Gate 1 Q-G) are written by
the owner before any result is seen::

    {"version": 1, "queries": [{"id", "intent", "lang", "kind", "query", "expected_files"}]}

``lang`` is ``es`` or ``en``; ES/EN variants of one question share an ``intent``. ``kind``
is ``concept`` or ``identifier`` (an exact name is asked for). :func:`parse_golden` is
strict: unknown or missing keys, duplicate IDs, an empty or repeated ``expected_files``, a
file the index does not hold, or a query or intent whose whole text is a template marker
(``REPLACE_WITH_...``, ``<...>``, or starting with TODO, FIXME, TBD or XXX) are errors that
name the query ID and the field, never the query text.

Metrics are computed over the ranking of chunks: a query's rank is the position of the
first chunk whose ``file_path`` is one of its expected files (None if none within the
depth). hit@k is the share of queries ranked within k; MRR@20 is the mean of 1/rank (0
beyond 20). They are broken down by language, by ``kind`` and by code vs docs (docs when
every expected file is Markdown). With 8-15 queries they are indicative: no threshold.

The evaluator talks to a :class:`Retriever` protocol, so Phase 4 can plug its hybrid
retriever and reranker into the same metrics. :class:`VectorRetriever` is Phase 3's.

**Golden v2 (Phase 4, Step 1; decisions F4-P1, Q1).** ``eval/retrieval_golden_v2.json``
(git-ignored) has ``"version": 2`` and, per query, the v1 keys plus ``answers`` (a non-empty
list of ``{"file", "start_line", "end_line"}``), ``split`` (``dev`` or ``holdout``) and an
optional ``detail`` for ``identifier`` queries (``definition``, ``usage``, ``casing``,
``partial``). :func:`parse_golden` stays the v1 parser, unchanged; :func:`parse_golden_v2`
also checks that every answer's file is one of the query's ``expected_files``, that its
lines exist, that it makes at least one indexed chunk relevant (the rule in
:mod:`src.evaluation.relevance`), and that queries sharing an ``intent`` (ES/EN pairs)
share a ``split``. :func:`load_golden` dispatches on the version. With v2, the metrics are
also computed per chunk (hit@1/3/5, MRR@5/@20, candidate recall) and per split; holdout
ranks are written to the baseline file but never printed, and ``--split`` (default
``dev``) chooses what is measured. ``--check-only`` validates a golden file against the
repository's chunks and prints only counts and quotas, without loading the index.

The baseline (``eval/retrieval_baseline.json``, versioned) records metrics, rank per ID,
the queries' sha256, the index identity, the corpus HEAD and versions: never query text.
It is never overwritten without ``--overwrite-baseline`` (an owner decision).

CLI: ``python -m src.evaluation.retrieval [--golden PATH] [--repo PATH] [--rules-file PATH]
[--json] [--write-baseline PATH [--overwrite-baseline]] [--review-dir DIR]
[--split dev|holdout|all] [--check-only [--v1-golden PATH]]``
(``make eval-retrieval EVAL_FLAGS=...``). ``--review-dir`` writes the full queries and the
retrieved code to a private directory (0700/0600) outside both repositories, for the
owner's review in their own terminal; it is refused inside either repository.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import logging
import os
import re
import stat
import sys
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import TYPE_CHECKING, Final, Protocol, TextIO

from llama_index.core import VectorStoreIndex
from llama_index.core.schema import BaseNode

from src.errors import (
    ConfigurationError,
    ExternalNetworkAccessError,
    GoldenQueriesError,
    InvalidQueryError,
    LocalStackError,
)
from src.evaluation.relevance import (
    RELEVANCE_RULE,
    Answer,
    candidate_recall,
    chunk_summary,
    first_relevant_chunk_rank,
    is_relevant,
)
from src.indexing.manifest import IndexManifest
from src.logging_config import configure_logging
from src.network_guard import NetworkGuard

if TYPE_CHECKING:
    from src.indexing.loading import LoadResult
    from src.retrieval.retriever import Mode, RetrievalPipeline

logger = logging.getLogger("src.evaluation.retrieval")

_COMPONENT: Final = "evaluation"
GOLDEN_VERSION: Final = 1
DEPTHS: Final = (1, 3, 5, 10, 20)
MRR_DEPTH: Final = 20
DEPTH: Final = 20  # Phase 4's RETRIEVE_TOP_K
LANGS: Final = frozenset({"es", "en"})
KINDS: Final = frozenset({"concept", "identifier"})
BASELINE_FORMAT: Final = "local-code-rag/retrieval-baseline"
USAGE_ERROR: Final = 2
_QUERY_KEYS: Final = frozenset({"id", "intent", "lang", "kind", "query", "expected_files"})
_ID_RE: Final = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")
# A whole-text template marker is never a real question: four slipped through Gate 2.
_PLACEHOLDER_RE: Final = re.compile(
    r"\s*(?:REPLACE_WITH_\w*|<[^<>\n]+>|(?:TODO|FIXME|TBD|XXX)\b.*)\s*", re.DOTALL
)
_PROJECT_ROOT: Final = Path(__file__).absolute().parents[2]
DEFAULT_GOLDEN: Final = _PROJECT_ROOT / "eval" / "retrieval_golden.json"
LIBRARIES: Final = ("chromadb", "llama-index-core", "llama-index-vector-stores-chroma", "ollama")
# --- Golden v2 (Phase 4, Step 1) ---
GOLDEN_V2: Final = 2
GOLDEN_VERSIONS: Final = (GOLDEN_VERSION, GOLDEN_V2)
SPLITS: Final = frozenset({"dev", "holdout"})
DETAILS: Final = frozenset({"definition", "usage", "casing", "partial"})
_V2_KEYS: Final = _QUERY_KEYS | {"answers", "split"}
_V2_OPTIONAL: Final = frozenset({"detail"})
_ANSWER_KEYS: Final = frozenset({"file", "start_line", "end_line"})
DEFAULT_GOLDEN_V2: Final = _PROJECT_ROOT / "eval" / "retrieval_golden_v2.json"
BASELINE_V2: Final = 2
# F4-P1 quotas for the owner's new queries (IDs not in the v1 file).
QUOTA_NEW: Final = 40
QUOTA_HOLDOUT: Final = 20


# --- golden queries ----------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class GoldenQuery:
    id: str
    intent: str
    lang: str
    kind: str
    query: str
    expected_files: tuple[str, ...]
    # Golden v2 (Phase 4): the labeled answers, the split and the identifier subtype.
    answers: tuple[Answer, ...] = ()
    split: str = "dev"
    detail: str | None = None


@dataclass(frozen=True, slots=True)
class FileCatalog:
    """What the golden v2 validator knows about one indexed file: its lines and chunk spans."""

    num_lines: int
    spans: tuple[tuple[int, int], ...]


def catalog_from_nodes(nodes: Sequence[BaseNode]) -> dict[str, FileCatalog]:
    """Per ``file_path``: the file's line count and its chunks' (start_line, end_line)."""
    lines: dict[str, int] = {}
    spans: dict[str, list[tuple[int, int]]] = {}
    for node in nodes:
        metadata = node.metadata
        path = str(metadata["file_path"])
        lines[path] = int(metadata["num_lines"])
        spans.setdefault(path, []).append((int(metadata["start_line"]), int(metadata["end_line"])))
    return {path: FileCatalog(lines[path], tuple(spans[path])) for path in sorted(lines)}


def is_placeholder(text: str) -> bool:
    """Whether ``text`` is a whole-text template marker, never a real question (Phase 5 too)."""
    return _PLACEHOLDER_RE.fullmatch(text) is not None


def is_valid_id(value: object) -> bool:
    """Whether ``value`` is a golden query ID (the pattern every golden file shares)."""
    return isinstance(value, str) and _ID_RE.fullmatch(value) is not None


def _where(position: int, raw: object) -> str:
    if isinstance(raw, dict) and isinstance(raw.get("id"), str) and _ID_RE.fullmatch(raw["id"]):
        return f"query {raw['id']!r}"
    return f"query #{position + 1}"


def _decode(data: bytes) -> tuple[object, object]:
    """The golden document's ``version`` and ``queries`` (shape checked, values not)."""
    try:
        document: object = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise GoldenQueriesError(
            f"the golden file is not UTF-8 JSON ({type(exc).__name__})"
        ) from exc
    if not isinstance(document, dict) or set(document) != {"version", "queries"}:
        raise GoldenQueriesError('the golden file must be an object with keys "version", "queries"')
    return document["version"], document["queries"]


def parse_golden(
    data: bytes, *, known_files: Collection[str] | None = None
) -> tuple[GoldenQuery, ...]:
    """Strictly parse a v1 golden file; :class:`GoldenQueriesError` names ID and field only."""
    golden_version, raw_queries = _decode(data)
    if golden_version != GOLDEN_VERSION:
        raise GoldenQueriesError(f"version must be {GOLDEN_VERSION}")
    return tuple(
        query
        for query, _, _ in _parse_queries(
            raw_queries, required=_QUERY_KEYS, optional=frozenset(), known_files=known_files
        )
    )


def _parse_queries(
    raw_queries: object,
    *,
    required: frozenset[str],
    optional: frozenset[str],
    known_files: Collection[str] | None,
) -> list[tuple[GoldenQuery, dict[str, object], str]]:
    """The v1 fields of every query, with its raw object and its ``where`` label."""
    if not isinstance(raw_queries, list) or not raw_queries:
        raise GoldenQueriesError("queries must be a non-empty list")
    queries: list[tuple[GoldenQuery, dict[str, object], str]] = []
    seen: set[str] = set()
    for position, raw in enumerate(raw_queries):
        where = _where(position, raw)
        if not isinstance(raw, dict):
            raise GoldenQueriesError(f"{where}: must be an object")
        unknown = sorted(set(raw) - required - optional)
        missing = sorted(required - set(raw))
        if unknown or missing:
            raise GoldenQueriesError(f"{where}: unknown keys {unknown}, missing keys {missing}")
        query_id = raw["id"]
        if not isinstance(query_id, str) or not _ID_RE.fullmatch(query_id):
            raise GoldenQueriesError(f"{where}: id must match {_ID_RE.pattern}")
        if query_id in seen:
            raise GoldenQueriesError(f"{where}: id is repeated")
        seen.add(query_id)
        for key in ("intent", "query"):
            if not isinstance(raw[key], str) or not raw[key].strip():
                raise GoldenQueriesError(f"{where}: {key} must be a non-empty string")
            if _PLACEHOLDER_RE.fullmatch(raw[key]):
                raise GoldenQueriesError(f"{where}: {key} looks like a template placeholder")
        if raw["lang"] not in LANGS:
            raise GoldenQueriesError(f"{where}: lang must be one of {sorted(LANGS)}")
        if raw["kind"] not in KINDS:
            raise GoldenQueriesError(f"{where}: kind must be one of {sorted(KINDS)}")
        files = raw["expected_files"]
        if (
            not isinstance(files, list)
            or not files
            or not all(isinstance(f, str) and f for f in files)
            or len(set(files)) != len(files)
        ):
            raise GoldenQueriesError(
                f"{where}: expected_files must be a non-empty list of distinct paths"
            )
        if known_files is not None:
            absent = [index for index, f in enumerate(files) if f not in known_files]
            if absent:
                raise GoldenQueriesError(
                    f"{where}: expected_files{absent} are not files in the index"
                )
        queries.append(
            (
                GoldenQuery(
                    query_id, raw["intent"], raw["lang"], raw["kind"], raw["query"], tuple(files)
                ),
                raw,
                where,
            )
        )
    return queries


def parse_golden_v2(
    data: bytes,
    *,
    known_files: Collection[str] | None = None,
    catalog: Mapping[str, FileCatalog] | None = None,
) -> tuple[GoldenQuery, ...]:
    """Strictly parse a v2 golden file (see the module docstring); errors never quote text.

    With ``catalog`` (from :func:`catalog_from_nodes`), answers are checked against the
    indexed files' lines and chunks, and ``expected_files`` against the catalog's files.
    """
    golden_version, raw_queries = _decode(data)
    if golden_version != GOLDEN_V2 or isinstance(golden_version, bool):
        raise GoldenQueriesError(f"version must be {GOLDEN_V2}")
    files = catalog.keys() if catalog is not None else known_files
    queries: list[GoldenQuery] = []
    for query, raw, where in _parse_queries(
        raw_queries, required=_V2_KEYS, optional=_V2_OPTIONAL, known_files=files
    ):
        if raw["split"] not in SPLITS:
            raise GoldenQueriesError(f"{where}: split must be one of {sorted(SPLITS)}")
        detail = raw.get("detail")
        if "detail" in raw:
            if query.kind != "identifier":
                raise GoldenQueriesError(f"{where}: detail is only for identifier queries")
            if detail not in DETAILS:
                raise GoldenQueriesError(f"{where}: detail must be one of {sorted(DETAILS)}")
        answers = _answers(raw["answers"], query, where, catalog)
        queries.append(
            replace(query, answers=answers, split=str(raw["split"]), detail=_opt(detail))
        )
    splits: dict[str, set[str]] = {}
    for query in queries:
        splits.setdefault(query.intent, set()).add(query.split)
    mixed = sorted(q.id for q in queries if len(splits[q.intent]) > 1)
    if mixed:
        raise GoldenQueriesError(
            f"queries {mixed}: queries that share an intent (ES/EN pairs) must share a split"
        )
    return tuple(queries)


def _opt(value: object) -> str | None:
    return value if isinstance(value, str) else None


def _answers(
    raw_answers: object,
    query: GoldenQuery,
    where: str,
    catalog: Mapping[str, FileCatalog] | None,
) -> tuple[Answer, ...]:
    if not isinstance(raw_answers, list) or not raw_answers:
        raise GoldenQueriesError(f"{where}: answers must be a non-empty list")
    found: list[Answer] = []
    for index, raw in enumerate(raw_answers):
        at = f"{where}: answers[{index}]"
        if not isinstance(raw, dict) or set(raw) != _ANSWER_KEYS:
            raise GoldenQueriesError(f"{at} must be an object with keys {sorted(_ANSWER_KEYS)}")
        file, start, end = raw["file"], raw["start_line"], raw["end_line"]
        if not isinstance(file, str) or file not in query.expected_files:
            raise GoldenQueriesError(f"{at}.file must be one of the query's expected_files")
        if not all(type(value) is int for value in (start, end)) or not 1 <= start <= end:
            raise GoldenQueriesError(f"{at}: lines must be integers with 1 <= start <= end")
        answer = Answer(file, start, end)
        if answer in found:
            raise GoldenQueriesError(f"{at} is repeated")
        if catalog is not None:
            entry = catalog[file]  # expected_files were checked against the catalog
            if end > entry.num_lines:
                raise GoldenQueriesError(
                    f"{at}.end_line is beyond the file's {entry.num_lines} lines"
                )
            if not any(is_relevant(file, s, e, (answer,)) for s, e in entry.spans):
                raise GoldenQueriesError(
                    f"{at} makes no indexed chunk relevant: no chunk covers at least half of "
                    "it, or half of itself (it could never be found)"
                )
        found.append(answer)
    return tuple(found)


def load_golden(
    data: bytes,
    *,
    known_files: Collection[str] | None = None,
    catalog: Mapping[str, FileCatalog] | None = None,
) -> tuple[int, tuple[GoldenQuery, ...]]:
    """The golden file's version and queries, through the parser of that version."""
    golden_version, _ = _decode(data)
    if golden_version == GOLDEN_V2 and not isinstance(golden_version, bool):
        return GOLDEN_V2, parse_golden_v2(data, known_files=known_files, catalog=catalog)
    if golden_version == GOLDEN_VERSION:
        return GOLDEN_VERSION, parse_golden(data, known_files=known_files)
    raise GoldenQueriesError(f"version must be one of {list(GOLDEN_VERSIONS)}")


def quota_report(queries: Sequence[GoldenQuery], v1_ids: Collection[str]) -> tuple[list[str], bool]:
    """Counts only (never text): the F4-P1 quotas over the new queries, and coverage."""
    new = [q for q in queries if q.id not in v1_ids]
    copies = [q for q in queries if q.id in v1_ids]
    holdout = [q for q in new if q.split == "holdout"]
    identifiers = sum(1 for q in new if q.kind == "identifier")
    spanish = sum(1 for q in new if q.lang == "es")
    checks = [
        (f"new queries >= {QUOTA_NEW}", len(new) >= QUOTA_NEW, len(new)),
        (f"new holdout queries >= {QUOTA_HOLDOUT}", len(holdout) >= QUOTA_HOLDOUT, len(holdout)),
        ("identifier >= 1/3 of the new", bool(new) and 3 * identifiers >= len(new), identifiers),
        ("ES >= 1/3 of the new", bool(new) and 3 * spanish >= len(new), spanish),
        ("v1 copies are all dev", all(q.split == "dev" for q in copies), len(copies)),
    ]
    lines = [f"queries {len(queries)}: {len(copies)} copied from v1, {len(new)} new"]
    lines += [f"  [{'OK' if ok else 'NO'}] {name}: {count}" for name, ok, count in checks]
    lines.append("  split    lang  kind        count")
    for split in sorted(SPLITS):
        for lang in sorted(LANGS):
            for kind in sorted(KINDS):
                count = sum(1 for q in queries if (q.split, q.lang, q.kind) == (split, lang, kind))
                lines.append(f"  {split:<9}{lang:<6}{kind:<12}{count}")
    details = {d: sum(1 for q in queries if q.detail == d) for d in sorted(DETAILS)}
    lines.append("  identifier detail: " + ", ".join(f"{d} {n}" for d, n in details.items()))
    held = [q for q in queries if q.split == "holdout"]
    for label, values, wanted in (
        ("languages", {q.lang for q in held}, LANGS),
        ("kinds", {q.kind for q in held}, KINDS),
    ):
        if values != wanted:
            lines.append(f"  WARNING: the holdout does not cover both {label}")
    return lines, all(ok for _, ok, _ in checks)


def golden_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# --- metrics (pure) ----------------------------------------------------------------------------


def first_relevant_rank(ranked_files: Sequence[str], expected: Collection[str]) -> int | None:
    """1-based position of the first chunk from an expected file, or None."""
    for position, file_path in enumerate(ranked_files, start=1):
        if file_path in expected:
            return position
    return None


def hit_at(ranks: Sequence[int | None], k: int) -> float:
    return sum(1 for r in ranks if r is not None and r <= k) / len(ranks) if ranks else 0.0


def mrr(ranks: Sequence[int | None], depth: int = MRR_DEPTH) -> float:
    return sum(1 / r for r in ranks if r is not None and r <= depth) / len(ranks) if ranks else 0.0


def summarize(ranks: Sequence[int | None]) -> dict[str, float | int]:
    summary: dict[str, float | int] = {"n": len(ranks)}
    for k in DEPTHS:
        summary[f"hit@{k}"] = round(hit_at(ranks, k), 4)
    summary[f"mrr@{MRR_DEPTH}"] = round(mrr(ranks), 4)
    return summary


# --- retrievers -------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RankedChunk:
    file_path: str
    start_line: int
    end_line: int
    symbol: str | None
    node_id: str
    cosine: float | None
    text: str
    score: float | None = None  # Phase 4: the reranker's public score (None without one)


class Retriever(Protocol):
    """What the evaluator needs: a name and a ranking of chunks for a query."""

    @property
    def name(self) -> str: ...

    def rank(self, query: str, depth: int) -> Sequence[RankedChunk]: ...


class VectorRetriever:
    """Phase 3's similarity search over a loaded, verified index."""

    def __init__(self, index: VectorStoreIndex) -> None:
        self._index = index

    @property
    def name(self) -> str:
        return "vector-cosine"

    def rank(self, query: str, depth: int) -> Sequence[RankedChunk]:
        from src.indexing.search import search

        return [
            RankedChunk(
                h.file_path, h.start_line, h.end_line, h.symbol, h.node_id, h.cosine, h.text
            )
            for h in search(self._index, query, top_k=depth)
        ]


class PipelineRetriever:
    """Phase 4, Step 6: the evaluator's view of the *same* composition ``retrieve()`` runs.

    It calls :meth:`RetrievalPipeline.run` with a fixed mode and returns everything the mode
    produced (the whole union, reranked or fused, up to ``max(depth, 2 * branch top-k)``),
    so the metrics at depth 20 and the candidate recall see what ``retrieve()`` cuts from.
    BM25-only candidates have no cosine: it stays ``None``, never invented.
    """

    def __init__(self, pipeline: RetrievalPipeline, mode: Mode) -> None:
        self._pipeline = pipeline
        self._mode = mode

    @property
    def name(self) -> str:
        return f"retriever-{self._mode.value}"

    def rank(self, query: str, depth: int) -> Sequence[RankedChunk]:
        limit = max(depth, 2 * self._pipeline.settings.branch_top_k)
        report = self._pipeline.run(query, mode=self._mode, top_n=limit)
        chunks = []
        for item in report.items:
            metadata = item.node.metadata
            symbol = metadata.get("symbol")
            chunks.append(
                RankedChunk(
                    str(metadata["file_path"]),
                    int(metadata["start_line"]),
                    int(metadata["end_line"]),
                    None if symbol is None else str(symbol),
                    item.node_id,
                    item.cosine,
                    item.node.get_content(),
                    item.score,
                )
            )
        return chunks


# --- evaluation --------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class QueryOutcome:
    query: GoldenQuery
    rank: int | None
    chunks: tuple[RankedChunk, ...]
    chunk_rank: int | None = None  # Phase 4: first relevant chunk (golden v2 only)


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    retriever: str
    depth: int
    outcomes: tuple[QueryOutcome, ...]
    metrics: dict[str, float | int]
    breakdown: dict[str, dict[str, dict[str, float | int]]]
    # Phase 4 (golden v2 only; None for v1, whose output is unchanged):
    chunk_metrics: dict[str, float | int] | None = None
    chunk_breakdown: dict[str, dict[str, dict[str, float | int]]] | None = None

    def ranks(self) -> dict[str, int | None]:
        return {o.query.id: o.rank for o in self.outcomes}

    def chunk_ranks(self) -> dict[str, int | None]:
        return {o.query.id: o.chunk_rank for o in self.outcomes}


def _chunk_block(outcomes: Sequence[QueryOutcome]) -> dict[str, float | int]:
    summary = chunk_summary([o.chunk_rank for o in outcomes])
    summary["candidate_recall"] = candidate_recall([o.chunk_rank is not None for o in outcomes])
    return summary


def _group(file_languages: Mapping[str, str], query: GoldenQuery) -> str:
    languages = {file_languages.get(f) for f in query.expected_files}
    return "docs" if languages == {"markdown"} else "code"


def evaluate(
    queries: Sequence[GoldenQuery],
    retriever: Retriever,
    file_languages: Mapping[str, str],
    *,
    depth: int = DEPTH,
) -> EvaluationResult:
    """Rank every query and compute metrics, overall and broken down.

    When every query has labeled answers (golden v2), chunk-level ranks, metrics and a
    breakdown that adds ``split`` and ``detail`` are computed too; candidate recall counts
    a relevant chunk anywhere in what the retriever returned.
    """
    chunk_level = bool(queries) and all(query.answers for query in queries)
    outcomes = []
    for query in queries:
        chunks = tuple(retriever.rank(query.query, depth))
        rank = first_relevant_rank([c.file_path for c in chunks], query.expected_files)
        chunk_rank = (
            first_relevant_chunk_rank(
                [(c.file_path, c.start_line, c.end_line) for c in chunks], query.answers
            )
            if chunk_level
            else None
        )
        outcomes.append(QueryOutcome(query, rank, chunks, chunk_rank))
    breakdown: dict[str, dict[str, dict[str, float | int]]] = {}
    for dimension, key in (
        ("lang", lambda q: q.lang),
        ("kind", lambda q: q.kind),
        ("target", lambda q: _group(file_languages, q)),
    ):
        groups: dict[str, list[int | None]] = {}
        for outcome in outcomes:
            groups.setdefault(key(outcome.query), []).append(outcome.rank)
        breakdown[dimension] = {name: summarize(r) for name, r in sorted(groups.items())}
    chunk_metrics = _chunk_block(outcomes) if chunk_level else None
    chunk_breakdown: dict[str, dict[str, dict[str, float | int]]] | None = None
    if chunk_level:
        chunk_breakdown = {}
        for dimension, key in (
            ("lang", lambda q: q.lang),
            ("kind", lambda q: q.kind),
            ("target", lambda q: _group(file_languages, q)),
            ("split", lambda q: q.split),
            ("detail", lambda q: q.detail or "-"),
        ):
            by_group: dict[str, list[QueryOutcome]] = {}
            for outcome in outcomes:
                by_group.setdefault(key(outcome.query), []).append(outcome)
            chunk_breakdown[dimension] = {
                name: _chunk_block(group) for name, group in sorted(by_group.items())
            }
    result = EvaluationResult(
        retriever.name,
        depth,
        tuple(outcomes),
        summarize([o.rank for o in outcomes]),
        breakdown,
        chunk_metrics,
        chunk_breakdown,
    )
    logger.info(
        "evaluation.done",
        extra={
            "component": _COMPONENT,
            "queries": len(outcomes),
            **{k: v for k, v in result.metrics.items() if k != "n"},
            **{k: v for k, v in (chunk_metrics or {}).items() if k != "n"},
        },
    )
    return result


def _libraries() -> dict[str, str]:
    found = {}
    for package in LIBRARIES:
        try:
            found[package] = version(package)
        except PackageNotFoundError:
            found[package] = "not installed"
    return found


def baseline_record(
    result: EvaluationResult, queries_sha256: str, manifest: IndexManifest
) -> dict[str, object]:
    """The versioned baseline: metrics and ranks by ID, index identity; no query text."""
    return {
        "format": BASELINE_FORMAT,
        "version": 1,
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "retriever": result.retriever,
        "depth": result.depth,
        "queries": {"sha256": queries_sha256, "count": len(result.outcomes)},
        "index": {
            "generation": manifest.generation,
            "nodes": manifest.nodes,
            "node_digest": manifest.node_digest,
            "embed_digest": manifest.embed_digest,
            "model": manifest.embedder.model,
            "model_digest": manifest.embedder.digest,
            "recipe_fingerprint": manifest.embedder.recipe_fingerprint,
        },
        "corpus_head": manifest.repo.head,
        "versions": _libraries(),
        "metrics": result.metrics,
        "breakdown": result.breakdown,
        "ranks": result.ranks(),
    }


def baseline_record_v2(
    result: EvaluationResult, queries_sha256: str, manifest: IndexManifest
) -> dict[str, object]:
    """The v2 baseline: file- and chunk-level metrics per split, ranks by ID, the relevance
    rule and the index identity. No query text, paths or line ranges."""
    by_split: dict[str, list[QueryOutcome]] = {"all": list(result.outcomes)}
    for outcome in result.outcomes:
        by_split.setdefault(outcome.query.split, []).append(outcome)
    return {
        "format": BASELINE_FORMAT,
        "version": BASELINE_V2,
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "retriever": result.retriever,
        "depth": result.depth,
        "relevance_rule": RELEVANCE_RULE,
        "queries": {
            "sha256": queries_sha256,
            "count": len(result.outcomes),
            "by_split": {s: len(o) for s, o in sorted(by_split.items()) if s != "all"},
        },
        "index": {
            "generation": manifest.generation,
            "nodes": manifest.nodes,
            "node_digest": manifest.node_digest,
            "embed_digest": manifest.embed_digest,
            "model": manifest.embedder.model,
            "model_digest": manifest.embedder.digest,
            "recipe_fingerprint": manifest.embedder.recipe_fingerprint,
        },
        "corpus_head": manifest.repo.head,
        "versions": _libraries(),
        "metrics": {
            split: {"file": summarize([o.rank for o in group]), "chunk": _chunk_block(group)}
            for split, group in sorted(by_split.items())
        },
        "chunk_breakdown": result.chunk_breakdown,
        "file_breakdown": result.breakdown,
        "ranks": {
            o.query.id: {"split": o.query.split, "file": o.rank, "chunk": o.chunk_rank}
            for o in result.outcomes
        },
    }


def without_holdout_ranks(record: dict[str, object]) -> dict[str, object]:
    """A copy for printing: per-query holdout ranks are never shown (only their count)."""
    ranks = record.get("ranks")
    if not isinstance(ranks, dict):
        return record
    kept = {
        k: v for k, v in ranks.items() if not (isinstance(v, dict) and v.get("split") == "holdout")
    }
    return {**record, "ranks": kept, "holdout_ranks_hidden": len(ranks) - len(kept)}


# --- review dump (the owner runs it) -----------------------------------------------------------


def _inside(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def write_review(
    result: EvaluationResult, directory: Path, forbidden_roots: Sequence[Path]
) -> Path:
    """Write queries and retrieved code to ``directory`` (0700, file 0600), outside repos."""
    target = directory.resolve()
    for root in forbidden_roots:
        if _inside(target, root.resolve()):
            raise InvalidQueryError(
                "--review-dir must be outside this repository and the indexed one; use mktemp -d."
            )
    target.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = target.lstat()
    if not stat.S_ISDIR(info.st_mode):
        raise InvalidQueryError("--review-dir is not a directory")
    os.chmod(target, 0o700)
    from src.indexing.search import sanitize

    lines: list[str] = []
    for outcome in result.outcomes:
        q = outcome.query
        lines.append(f"=== {q.id} [{q.lang}, {q.kind}, intent {q.intent}] rank {outcome.rank}")
        lines.append(f"query: {sanitize(q.query)}")
        lines.append(f"expected: {', '.join(q.expected_files)}")
        for position, chunk in enumerate(outcome.chunks[:5], start=1):
            mark = "*" if chunk.file_path in q.expected_files else " "
            cosine = "-" if chunk.cosine is None else f"{chunk.cosine:.4f}"
            lines.append(
                f"--- {mark}{position} {chunk.file_path}:{chunk.start_line}-{chunk.end_line} "
                f"{chunk.symbol or '-'} cos {cosine}"
            )
            lines.append(sanitize(chunk.text))
        lines.append("")
    path = target / "review.txt"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0), 0o600)
    try:
        view = memoryview("\n".join(lines).encode("utf-8"))
        while view:
            view = view[os.write(fd, view) :]
    finally:
        os.close(fd)
    os.chmod(path, 0o600)
    return path


# --- CLI ---------------------------------------------------------------------------------------


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.evaluation.retrieval",
        description="Evaluate retrieval on the golden queries (ranks by ID; no query text).",
    )
    parser.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN, help="golden queries file")
    parser.add_argument("--repo", type=Path, help="repository root (default: REPO_PATH)")
    parser.add_argument(
        "--rules-file", type=Path, help="ingestion rules (default: INGEST_IGNORE_FILE)"
    )
    parser.add_argument("--json", action="store_true", help="print the result as JSON")
    parser.add_argument("--write-baseline", type=Path, help="write the baseline to this file")
    parser.add_argument("--overwrite-baseline", action="store_true", help="owner decision only")
    parser.add_argument("--review-dir", type=Path, help="owner only: dump queries and code here")
    parser.add_argument(
        "--split",
        choices=("dev", "holdout", "all"),
        default="dev",
        help="golden v2: which queries to measure (default dev; v1 queries are all dev)",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="validate the golden file against the repository's chunks and print counts and "
        "quotas only (no index, no Ollama)",
    )
    parser.add_argument(
        "--v1-golden",
        type=Path,
        default=DEFAULT_GOLDEN,
        help="with --check-only: the v1 file, whose IDs are not counted as new",
    )
    parser.add_argument(
        "--mode",
        choices=(
            "vector",
            "bm25",
            "hybrid",
            "vector_rerank",
            "hybrid_rerank",
            "vector_rerank_vote",
            "hybrid_rerank_vote",
        ),
        help="Phase 4: evaluate this mode of the complete retriever instead of Phase 3's "
        "vector search (baselines stay vector-only)",
    )
    return parser


def _pipeline_retriever(loaded: LoadResult, nodes: Sequence[BaseNode], mode_name: str) -> Retriever:
    """The Step 5 composition for ``mode_name``, built once over the loaded, verified index."""
    from src.retrieval.retriever import Mode, RetrievalSettings, build_retriever

    mode = Mode(mode_name)
    configured = RetrievalSettings.from_config()
    settings = RetrievalSettings(
        mode, configured.top_n, configured.branch_top_k, configured.rrf_k, configured.weights
    )
    pipeline = build_retriever(
        loaded.index, nodes, node_digest=loaded.manifest.node_digest, settings=settings
    )
    return PipelineRetriever(pipeline, mode)


def _v1_ids(path: Path) -> frozenset[str]:
    """IDs of the v1 golden file (empty if it is absent); its text is never printed."""
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return frozenset()
    except OSError as error:
        raise GoldenQueriesError(
            f"cannot read the v1 golden file ({type(error).__name__})"
        ) from error
    return frozenset(query.id for query in parse_golden(data))


def _fail(out: TextIO, code: int, name: str, error: Exception | str) -> int:
    logger.error(
        "evaluation.failed",
        extra={"component": _COMPONENT, "exit_code": code, "error_type": type(error).__name__},
    )
    out.write(f"[FAIL] evaluation: {error}\n")
    out.write(f"RESULT: FAIL (exit {code} {name})\n")
    return code


def render(result: EvaluationResult) -> str:
    m = result.metrics
    lines = [
        f"Retriever {result.retriever}, depth {result.depth}, {m['n']} queries",
        "  " + "  ".join(f"{k} {v}" for k, v in m.items() if k != "n"),
    ]
    for dimension, groups in result.breakdown.items():
        for name, summary in groups.items():
            lines.append(
                f"  {dimension}={name} (n={summary['n']}): hit@1 {summary['hit@1']}  "
                f"hit@5 {summary['hit@5']}  mrr@20 {summary['mrr@20']}"
            )
    if result.chunk_metrics is not None:
        return "\n".join(lines + _render_chunks(result)) + "\n"
    lines.append(
        "  ranks: "
        + ", ".join(f"{k}={v if v is not None else '-'}" for k, v in result.ranks().items())
    )
    return "\n".join(lines) + "\n"


def _render_chunks(result: EvaluationResult) -> list[str]:
    """Golden v2: chunk-level lines; per-query ranks only outside the holdout."""
    chunk = result.chunk_metrics or {}
    lines = ["  chunk: " + "  ".join(f"{k} {v}" for k, v in chunk.items() if k != "n")]
    for dimension, groups in (result.chunk_breakdown or {}).items():
        for name, summary in groups.items():
            lines.append(
                f"  chunk {dimension}={name} (n={summary['n']}): "
                f"hit@1 {summary['chunk_hit@1']}  hit@5 {summary['chunk_hit@5']}  "
                f"mrr@5 {summary['chunk_mrr@5']}"
            )
    shown = [o for o in result.outcomes if o.query.split != "holdout"]
    hidden = len(result.outcomes) - len(shown)

    def mark(value: int | None) -> str:
        return "-" if value is None else str(value)

    lines.append(
        "  ranks (file/chunk): "
        + ", ".join(f"{o.query.id}={mark(o.rank)}/{mark(o.chunk_rank)}" for o in shown)
    )
    if hidden:
        lines.append(f"  holdout: {hidden} queries; per-query ranks are not shown")
    return lines


def main(argv: Sequence[str] | None = None, *, stdout: TextIO | None = None) -> int:
    """CLI entry point; returns the process exit code."""
    args = _parser().parse_args(argv)
    configure_logging()
    out = stdout if stdout is not None else sys.stdout
    from src.indexing.build_index import ExitCode, exit_code_for, load_index_with_report
    from src.ingestion.chunker import chunk_documents
    from src.ingestion.loader import load_repository

    try:
        config = importlib.import_module("src.config")
        repo: Path = args.repo if args.repo is not None else config.REPO_PATH
        rules_file: Path = (
            args.rules_file if args.rules_file is not None else config.INGEST_IGNORE_FILE
        )
        allowed: frozenset[str] = config.LOCAL_ALLOWED_HOSTS
    except ConfigurationError as error:
        return _fail(out, ExitCode.CONFIGURATION, ExitCode.CONFIGURATION.name, error)
    if (
        args.write_baseline is not None
        and args.write_baseline.exists()
        and not args.overwrite_baseline
    ):
        return _fail(
            out,
            USAGE_ERROR,
            "USAGE",
            "the baseline exists; overwriting it is an owner decision (--overwrite-baseline)",
        )
    if args.mode is not None and args.write_baseline is not None:
        return _fail(
            out, USAGE_ERROR, "USAGE", "baselines are vector-only; drop --mode to write one"
        )
    try:
        data = args.golden.read_bytes()
    except OSError as error:
        return _fail(
            out, USAGE_ERROR, "USAGE", f"cannot read the golden file ({type(error).__name__})"
        )
    with NetworkGuard(allowed_hosts=allowed) as guard:
        try:
            nodes = chunk_documents(load_repository(repo, rules_file=rules_file))
            languages = {str(n.metadata["file_path"]): str(n.metadata["language"]) for n in nodes}
            golden_version, queries = load_golden(
                data, known_files=languages.keys(), catalog=catalog_from_nodes(nodes)
            )
            if args.check_only:
                if golden_version != GOLDEN_V2:
                    raise GoldenQueriesError("--check-only needs a version 2 golden file")
                check_lines, quotas_met = quota_report(queries, _v1_ids(args.v1_golden))
            else:
                if args.split != "all":
                    queries = tuple(q for q in queries if q.split == args.split)
                if not queries:
                    raise GoldenQueriesError(f"no queries in split {args.split!r}")
                loaded = load_index_with_report(nodes, repo_path=repo)
                try:
                    chosen: Retriever = VectorRetriever(loaded.index)
                    if args.mode is not None:
                        chosen = _pipeline_retriever(loaded, nodes, args.mode)
                    result = evaluate(queries, chosen, languages)
                finally:
                    loaded.close()
                if args.review_dir is not None:
                    write_review(result, args.review_dir, [_PROJECT_ROOT, repo])
        except (GoldenQueriesError, InvalidQueryError) as error:
            return _fail(out, USAGE_ERROR, "USAGE", error)
        except LocalStackError as error:
            code = exit_code_for(error)
            return _fail(out, int(code), code.name, error)
    if guard.violations:
        first = guard.violations[0]
        blocked = ExternalNetworkAccessError(first.operation, first.destination)
        return _fail(out, ExitCode.EXTERNAL_NETWORK, ExitCode.EXTERNAL_NETWORK.name, blocked)
    if args.check_only:
        out.write("\n".join(check_lines) + "\n")
        if not quotas_met:
            return _fail(out, USAGE_ERROR, "USAGE", "the golden file misses a quota (above)")
        out.write(f"queries sha256 {golden_sha256(data)}\nRESULT: OK (valid; quotas met)\n")
        return int(ExitCode.OK)
    if golden_version == GOLDEN_V2:
        record = baseline_record_v2(result, golden_sha256(data), loaded.manifest)
    else:
        record = baseline_record(result, golden_sha256(data), loaded.manifest)
    if args.write_baseline is not None:
        args.write_baseline.write_text(
            json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    if args.json:
        shown = without_holdout_ranks(record) if golden_version == GOLDEN_V2 else record
        out.write(json.dumps(shown, indent=2, ensure_ascii=False) + "\n")
    else:
        out.write(render(result))
        out.write(f"queries sha256 {record['queries']['sha256']}\nRESULT: OK\n")  # type: ignore[index]
    return int(ExitCode.OK)


if __name__ == "__main__":
    raise SystemExit(main())

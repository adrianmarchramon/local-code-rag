"""Phase 4, Step 6: the ablation on the dev split and the owner's decision rule (F4-R6).

Every mode runs through :class:`~src.evaluation.retrieval.PipelineRetriever`, i.e. the same
``RetrievalPipeline.run()`` that ``retrieve()`` calls, over one pipeline built once (BM25 and
the reranker loaded once). Per mode: chunk hit@1/3/5, MRR@5/@20 and candidate recall, the
breakdown by language and kind, file-level metrics, the regressions against the vector mode
(:func:`~src.evaluation.relevance.regressions`, with their dev IDs) and the latency p50/p95.

**Only the dev split** is read from the golden file; the holdout never enters this module,
and the control against ``eval/retrieval_baseline_v2.json`` reads that file's dev entries
only and reports booleans.

**The rule, fixed before measuring (F4-R6):** among ``vector``, ``hybrid``,
``vector_rerank`` and ``hybrid_rerank`` (``bm25`` is diagnostic), discard every mode with a
regression against ``vector``; the highest chunk MRR@5 wins; ties go to hit@5, then fewer
components, then the lower p95. If ``vector`` wins, no component helps: stop and ask the
owner.

The output file (``eval/retrieval_ablation_dev.json`` by default, never overwritten without
``--overwrite``) holds IDs, ranks and aggregates: no query text, paths or line ranges.
"""

from __future__ import annotations

import argparse
import importlib
import json
import logging
import os
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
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
from src.evaluation.relevance import RELEVANCE_RULE, regressions
from src.evaluation.retrieval import (
    GOLDEN_V2,
    EvaluationResult,
    RankedChunk,
    Retriever,
    catalog_from_nodes,
    golden_sha256,
    load_golden,
)
from src.logging_config import configure_logging
from src.network_guard import NetworkGuard

logger = logging.getLogger(__name__)

_COMPONENT: Final = "evaluation"
_PROJECT_ROOT: Final = Path(__file__).absolute().parents[2]
ABLATION_FORMAT: Final = "local-code-rag/retrieval-ablation"
ABLATION_VERSION: Final = 1
DEFAULT_GOLDEN: Final = _PROJECT_ROOT / "eval" / "retrieval_golden_v2.json"
DEFAULT_BASELINE: Final = _PROJECT_ROOT / "eval" / "retrieval_baseline_v2.json"
DEFAULT_OUT: Final = _PROJECT_ROOT / "eval" / "retrieval_ablation_dev.json"
ALL_MODES: Final = (
    "vector",
    "bm25",
    "hybrid",
    "vector_rerank",
    "hybrid_rerank",
    "vector_rerank_vote",
    "hybrid_rerank_vote",
)
DECISION_MODES: Final = (
    "vector",
    "hybrid",
    "vector_rerank",
    "hybrid_rerank",
    "vector_rerank_vote",
    "hybrid_rerank_vote",
)
COMPONENTS: Final = {
    "vector": 1,
    "bm25": 1,
    "hybrid": 2,
    "vector_rerank": 2,
    "hybrid_rerank": 3,
    "vector_rerank_vote": 2,
    "hybrid_rerank_vote": 3,
}
RULE: Final = (
    "dev only; discard any mode with a regression against vector; highest chunk MRR@5; ties: "
    "hit@5, then fewer components, then lower p95; vector winning means stop and ask"
)
USAGE_ERROR: Final = 2


class TimedRetriever:
    """A :class:`Retriever` that records how long each ``rank()`` call takes (ms)."""

    def __init__(self, inner: Retriever) -> None:
        self._inner = inner
        self.durations_ms: list[float] = []

    @property
    def name(self) -> str:
        return self._inner.name

    def rank(self, query: str, depth: int) -> Sequence[RankedChunk]:
        started = time.perf_counter()
        chunks = self._inner.rank(query, depth)
        self.durations_ms.append((time.perf_counter() - started) * 1000)
        return chunks


def _percentile(values: Sequence[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(q * (len(ordered) - 1)))] if ordered else 0.0


@dataclass(frozen=True, slots=True)
class ModeRow:
    """One mode's results on dev (IDs and numbers only)."""

    mode: str
    chunk: dict[str, float | int]
    file: dict[str, float | int]
    chunk_by_lang: dict[str, dict[str, float | int]]
    chunk_by_kind: dict[str, dict[str, float | int]]
    ranks: dict[str, int | None]
    regressions: tuple[tuple[str, str], ...]
    p50_ms: float
    p95_ms: float

    @property
    def components(self) -> int:
        return COMPONENTS[self.mode]

    def as_record(self) -> dict[str, object]:
        return {
            "components": self.components,
            "chunk": self.chunk,
            "file": self.file,
            "chunk_by_lang": self.chunk_by_lang,
            "chunk_by_kind": self.chunk_by_kind,
            "regressions": {
                "count": len(self.regressions),
                "ids": [{"id": i, "reason": r} for i, r in self.regressions],
            },
            "latency_ms": {"p50": round(self.p50_ms, 1), "p95": round(self.p95_ms, 1)},
            "ranks": self.ranks,
        }


def mode_row(
    mode: str,
    result: EvaluationResult,
    durations_ms: Sequence[float],
    vector_ranks: Mapping[str, int | None],
    identifiers: frozenset[str],
) -> ModeRow:
    """Summarize one mode's evaluation, with its regressions against ``vector_ranks``."""
    ranks = result.chunk_ranks()
    breakdown = result.chunk_breakdown or {}
    found = regressions(vector_ranks, ranks, identifiers)
    return ModeRow(
        mode=mode,
        chunk=dict(result.chunk_metrics or {}),
        file=dict(result.metrics),
        chunk_by_lang=breakdown.get("lang", {}),
        chunk_by_kind=breakdown.get("kind", {}),
        ranks=ranks,
        regressions=tuple((r.query_id, r.reason) for r in found),
        p50_ms=_percentile(durations_ms, 0.5),
        p95_ms=_percentile(durations_ms, 0.95),
    )


@dataclass(frozen=True, slots=True)
class Decision:
    order: tuple[str, ...]
    excluded: dict[str, int]
    winner: str
    stop: bool

    def as_record(self) -> dict[str, object]:
        return {
            "rule": RULE,
            "excluded_for_regressions": self.excluded,
            "order": list(self.order),
            "winner": self.winner,
            "stop_and_ask": self.stop,
        }


def decide(rows: Mapping[str, ModeRow]) -> Decision:
    """Apply F4-R6 (pure; see the module docstring)."""
    missing = [m for m in DECISION_MODES if m not in rows]
    if missing:
        raise InvalidQueryError(f"the rule needs every decision mode; missing {missing}")
    excluded = {m: len(rows[m].regressions) for m in DECISION_MODES if rows[m].regressions}
    eligible = [m for m in DECISION_MODES if m not in excluded]

    def key(mode: str) -> tuple[float, float, int, float]:
        row = rows[mode]
        return (
            -float(row.chunk["chunk_mrr@5"]),
            -float(row.chunk["chunk_hit@5"]),
            row.components,
            row.p95_ms,
        )

    order = tuple(sorted(eligible, key=key))
    winner = order[0]
    return Decision(order, excluded, winner, stop=winner == "vector")


def baseline_dev_control(
    baseline: Mapping[str, object], golden_sha: str, vector: EvaluationResult
) -> dict[str, bool]:
    """Booleans only: does the vector mode reproduce the dev part of the v2 baseline?"""
    queries = baseline.get("queries")
    ranks = baseline.get("ranks")
    same_golden = isinstance(queries, dict) and queries.get("sha256") == golden_sha
    if not isinstance(ranks, dict):
        return {"same_golden": same_golden, "vector_matches_baseline_dev": False}
    dev = {
        query_id: entry
        for query_id, entry in ranks.items()
        if isinstance(entry, dict) and entry.get("split") == "dev"
    }
    mine = {o.query.id: (o.rank, o.chunk_rank) for o in vector.outcomes}
    theirs = {query_id: (entry.get("file"), entry.get("chunk")) for query_id, entry in dev.items()}
    return {"same_golden": same_golden, "vector_matches_baseline_dev": mine == theirs}


# --- CLI ---------------------------------------------------------------------------------------


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.evaluation.ablation",
        description="Ablation of the retrieval modes on the golden v2 dev split (IDs and "
        "aggregates only; the holdout is never read).",
    )
    parser.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN, help="golden v2 file")
    parser.add_argument(
        "--baseline", type=Path, default=DEFAULT_BASELINE, help="v2 baseline (dev entries only)"
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="the ablation record")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing record")
    parser.add_argument("--repo", type=Path, help="repository root (default: REPO_PATH)")
    parser.add_argument(
        "--rules-file", type=Path, help="ingestion rules (default: INGEST_IGNORE_FILE)"
    )
    return parser


def _fail(out: TextIO, code: int, name: str, error: Exception | str) -> int:
    logger.error(
        "ablation.failed",
        extra={"component": _COMPONENT, "exit_code": code, "error_type": type(error).__name__},
    )
    out.write(f"[FAIL] ablation: {error}\n")
    out.write(f"RESULT: FAIL (exit {code} {name})\n")
    return code


def render(rows: Mapping[str, ModeRow], decision: Decision, control: Mapping[str, bool]) -> str:
    lines = [
        "mode                hit@1  hit@3  hit@5  mrr@5  mrr@20 recall  es_hit@5 en_hit@5  "
        "regr  p50_s  p95_s"
    ]
    for mode, row in rows.items():
        c = row.chunk
        lang = row.chunk_by_lang
        lines.append(
            f"{mode:<19} {c['chunk_hit@1']:<6} {c['chunk_hit@3']:<6} {c['chunk_hit@5']:<6} "
            f"{c['chunk_mrr@5']:<6} {c['chunk_mrr@20']:<6} {c['candidate_recall']:<7} "
            f"{lang.get('es', {}).get('chunk_hit@5', '-'):<8} "
            f"{lang.get('en', {}).get('chunk_hit@5', '-'):<9} "
            f"{len(row.regressions):<5} {row.p50_ms / 1000:<6.2f} {row.p95_ms / 1000:.2f}"
        )
    for mode, row in rows.items():
        if row.regressions:
            listed = ", ".join(f"{i} ({r})" for i, r in row.regressions)
            lines.append(f"  regressions {mode}: {listed}")
    lines.append(f"control: {dict(control)}")
    lines.append(
        f"rule: excluded {decision.excluded or '{}'}; order {list(decision.order)}; "
        f"winner {decision.winner}; stop and ask: {decision.stop}"
    )
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None, *, stdout: TextIO | None = None) -> int:
    """CLI entry point; returns the process exit code."""
    os.environ["ORT_DISABLE_TELEMETRY"] = "1"  # before anything could import onnxruntime
    args = _parser().parse_args(argv)
    configure_logging()
    out = stdout if stdout is not None else sys.stdout
    from src.evaluation.retrieval import PipelineRetriever, evaluate
    from src.indexing.build_index import ExitCode, exit_code_for, load_index_with_report
    from src.ingestion.chunker import chunk_documents
    from src.ingestion.loader import load_repository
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
    if args.out.exists() and not args.overwrite:
        return _fail(out, USAGE_ERROR, "USAGE", "the record exists; pass --overwrite to replace")
    try:
        data = args.golden.read_bytes()
        baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        return _fail(out, USAGE_ERROR, "USAGE", f"cannot read an input ({type(error).__name__})")
    rows: dict[str, ModeRow] = {}
    with NetworkGuard(allowed_hosts=allowed) as guard:
        try:
            nodes = chunk_documents(load_repository(repo, rules_file=rules_file))
            languages = {str(n.metadata["file_path"]): str(n.metadata["language"]) for n in nodes}
            version, queries = load_golden(
                data, known_files=languages.keys(), catalog=catalog_from_nodes(nodes)
            )
            if version != GOLDEN_V2:
                raise GoldenQueriesError("the ablation needs a version 2 golden file")
            dev = tuple(q for q in queries if q.split == "dev")  # the holdout stops here
            identifiers = frozenset(q.id for q in dev if q.kind == "identifier")
            loaded = load_index_with_report(nodes, repo_path=repo)
            try:
                settings = RetrievalSettings(
                    Mode.HYBRID_RERANK,
                    configured.top_n,
                    configured.branch_top_k,
                    configured.rrf_k,
                    configured.weights,
                )
                pipeline = build_retriever(
                    loaded.index, nodes, node_digest=loaded.manifest.node_digest, settings=settings
                )
                results: dict[str, tuple[EvaluationResult, list[float]]] = {}
                for mode in ALL_MODES:
                    timed = TimedRetriever(PipelineRetriever(pipeline, Mode(mode)))
                    results[mode] = (evaluate(dev, timed, languages), timed.durations_ms)
            finally:
                loaded.close()
        except (GoldenQueriesError, InvalidQueryError) as error:
            return _fail(out, USAGE_ERROR, "USAGE", error)
        except LocalStackError as error:
            code = exit_code_for(error)
            return _fail(out, int(code), code.name, error)
    if guard.violations:
        first = guard.violations[0]
        blocked = ExternalNetworkAccessError(first.operation, first.destination)
        return _fail(out, ExitCode.EXTERNAL_NETWORK, ExitCode.EXTERNAL_NETWORK.name, blocked)
    vector_ranks = results["vector"][0].chunk_ranks()
    for mode, (result, durations) in results.items():
        rows[mode] = mode_row(mode, result, durations, vector_ranks, identifiers)
    decision = decide(rows)
    control = baseline_dev_control(baseline, golden_sha256(data), results["vector"][0])
    record = {
        "format": ABLATION_FORMAT,
        "version": ABLATION_VERSION,
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "split": "dev",
        "queries": {"sha256": golden_sha256(data), "dev": len(dev)},
        "relevance_rule": RELEVANCE_RULE,
        "index": {
            "generation": loaded.manifest.generation,
            "node_digest": loaded.manifest.node_digest,
        },
        "corpus_head": loaded.manifest.repo.head,
        "settings": {
            "branch_top_k": configured.branch_top_k,
            "rrf_k": configured.rrf_k,
            "rrf_weights": dict(configured.weights),
            "top_n": configured.top_n,
        },
        "control": control,
        "modes": {mode: row.as_record() for mode, row in rows.items()},
        "decision": decision.as_record(),
    }
    args.out.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    out.write(render(rows, decision, control))
    out.write(f"queries sha256 {golden_sha256(data)} (dev {len(dev)})\nRESULT: OK\n")
    return int(ExitCode.OK)


if __name__ == "__main__":
    raise SystemExit(main())

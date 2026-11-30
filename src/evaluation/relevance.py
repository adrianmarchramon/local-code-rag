"""Phase 4, Step 1: chunk-level relevance, its metrics and the regression comparator (pure).

Phase 3 counted a hit when *a chunk of an expected file* was retrieved, even a heading-only
chunk that does not answer (decisions 14.10, 14.12). Golden v2 labels the answer itself, as
line ranges (:class:`Answer`), and a retrieved chunk is relevant when it covers enough of one
(decision F4-P1), in integer arithmetic so that the rule has no rounding edge::

    overlap  = max(0, min(chunk_end, answer_end) - max(chunk_start, answer_start) + 1)
    relevant = same file and 2 * overlap >= min(chunk_lines, answer_lines)

Lines are 1-based and inclusive, as in the node contract. A chunk inside the answer, or an
answer inside the chunk, is always relevant; one that only grazes it is not.

The comparator (decision F4-P2, owner's reading Q11: per query) reports every query that a
candidate ranking makes worse than the vector baseline: a query that had a relevant chunk
in the vector top-5 must still have one (not necessarily the same) in the candidate top-5,
and an ``identifier`` query ranked 1st must stay 1st.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Final

RELEVANCE_RULE: Final = (
    "chunk-level: same file and 2*overlap >= min(chunk_lines, answer_lines), with "
    "overlap = max(0, min(chunk_end, answer_end) - max(chunk_start, answer_start) + 1); "
    "lines 1-based and inclusive"
)
CHUNK_HIT_DEPTHS: Final = (1, 3, 5)
CHUNK_MRR_DEPTHS: Final = (5, 20)
REGRESSION_DEPTH: Final = 5


@dataclass(frozen=True, slots=True)
class Answer:
    """A labeled answer span: ``file`` (a node ``file_path``), lines ``start_line..end_line``."""

    file: str
    start_line: int
    end_line: int

    @property
    def lines(self) -> int:
        return self.end_line - self.start_line + 1


def line_overlap(start_a: int, end_a: int, start_b: int, end_b: int) -> int:
    """Number of lines two inclusive ranges share (0 when disjoint)."""
    return max(0, min(end_a, end_b) - max(start_a, start_b) + 1)


def is_relevant(file_path: str, start_line: int, end_line: int, answers: Iterable[Answer]) -> bool:
    """Whether a chunk covers enough of one of the answers (the rule in the module docstring)."""
    chunk_lines = end_line - start_line + 1
    for answer in answers:
        if answer.file != file_path:
            continue
        overlap = line_overlap(start_line, end_line, answer.start_line, answer.end_line)
        if overlap and 2 * overlap >= min(chunk_lines, answer.lines):
            return True
    return False


def first_relevant_chunk_rank(
    chunks: Sequence[tuple[str, int, int]], answers: Sequence[Answer]
) -> int | None:
    """1-based position of the first relevant ``(file_path, start_line, end_line)``, or None."""
    for position, (file_path, start, end) in enumerate(chunks, start=1):
        if is_relevant(file_path, start, end, answers):
            return position
    return None


def _hit(ranks: Sequence[int | None], k: int) -> float:
    return sum(1 for r in ranks if r is not None and r <= k) / len(ranks) if ranks else 0.0


def _mrr(ranks: Sequence[int | None], depth: int) -> float:
    return sum(1 / r for r in ranks if r is not None and r <= depth) / len(ranks) if ranks else 0.0


def chunk_summary(ranks: Sequence[int | None]) -> dict[str, float | int]:
    """n, hit@1/3/5 and MRR@5/@20 of chunk-level ranks, rounded to 4 decimals."""
    summary: dict[str, float | int] = {"n": len(ranks)}
    for k in CHUNK_HIT_DEPTHS:
        summary[f"chunk_hit@{k}"] = round(_hit(ranks, k), 4)
    for depth in CHUNK_MRR_DEPTHS:
        summary[f"chunk_mrr@{depth}"] = round(_mrr(ranks, depth), 4)
    return summary


def candidate_recall(found: Sequence[bool]) -> float:
    """Share of queries whose candidate set (all branches, before any cut) holds an answer."""
    return round(sum(found) / len(found), 4) if found else 0.0


@dataclass(frozen=True, slots=True)
class Regression:
    query_id: str
    reason: str
    vector_rank: int | None
    candidate_rank: int | None


def regressions(
    vector: Mapping[str, int | None],
    candidate: Mapping[str, int | None],
    identifiers: Collection[str],
) -> list[Regression]:
    """Every query the candidate makes worse than the vector baseline (chunk-level ranks).

    ``vector`` and ``candidate`` map query IDs to the rank of their first relevant chunk;
    both must hold the same IDs. Sorted by query ID, so the report is deterministic.
    """
    if set(vector) != set(candidate):
        raise ValueError("the two rankings must cover the same query IDs")
    found: list[Regression] = []
    for query_id in sorted(vector):
        before, after = vector[query_id], candidate[query_id]
        if query_id in identifiers and before == 1 and after != 1:
            found.append(Regression(query_id, "identifier lost rank 1", before, after))
        elif (
            before is not None
            and before <= REGRESSION_DEPTH
            and (after is None or after > REGRESSION_DEPTH)
        ):
            found.append(Regression(query_id, "left the top 5", before, after))
    return found

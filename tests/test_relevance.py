"""Phase 4, Step 1: chunk-level relevance, metrics and the regression comparator (pure)."""

from __future__ import annotations

import pytest

from src.evaluation.relevance import (
    RELEVANCE_RULE,
    Answer,
    candidate_recall,
    chunk_summary,
    first_relevant_chunk_rank,
    is_relevant,
    line_overlap,
    regressions,
)


def test_line_overlap_counts_shared_inclusive_lines() -> None:
    assert line_overlap(1, 10, 6, 15) == 5
    assert line_overlap(1, 10, 10, 20) == 1
    assert line_overlap(1, 10, 11, 20) == 0
    assert line_overlap(5, 7, 1, 100) == 3


@pytest.mark.parametrize(
    ("chunk", "answer", "relevant"),
    [
        ((1, 10), (6, 15), True),  # exactly half of both (2*5 >= 10)
        ((1, 10), (7, 16), False),  # 4 of 10 lines: just under half
        ((5, 7), (1, 100), True),  # the chunk lies inside the answer
        ((1, 100), (50, 52), True),  # the answer lies inside the chunk
        ((1, 10), (10, 30), False),  # grazes it by one line
        ((1, 1), (1, 1), True),  # one-line chunk and answer
        ((1, 10), (20, 30), False),  # disjoint
    ],
    ids=["half", "under_half", "chunk_inside", "answer_inside", "grazing", "one_line", "disjoint"],
)
def test_the_relevance_rule_at_its_edges(
    chunk: tuple[int, int], answer: tuple[int, int], relevant: bool
) -> None:
    assert is_relevant("a.py", *chunk, [Answer("a.py", *answer)]) is relevant


def test_another_file_is_never_relevant_and_any_answer_may_match() -> None:
    answers = [Answer("b.py", 1, 10), Answer("a.py", 40, 60)]

    assert not is_relevant("a.py", 1, 10, answers[:1])
    assert is_relevant("a.py", 45, 50, answers)
    assert (
        first_relevant_chunk_rank([("b.py", 30, 40), ("a.py", 1, 5), ("a.py", 41, 59)], answers)
        == 3
    )
    assert first_relevant_chunk_rank([("c.py", 1, 5)], answers) is None


def test_a_file_hit_that_does_not_answer_is_not_a_chunk_hit() -> None:
    # The heading-only chunk of the right file: Phase 3 counted it as a hit (14.12).
    answers = [Answer("a.py", 20, 40)]
    ranked = [("a.py", 1, 3), ("a.py", 20, 40)]

    assert first_relevant_chunk_rank(ranked, answers) == 2


def test_chunk_metrics_by_hand() -> None:
    summary = chunk_summary([1, 2, 6, None])

    assert summary == {
        "n": 4,
        "chunk_hit@1": 0.25,
        "chunk_hit@3": 0.5,
        "chunk_hit@5": 0.5,
        "chunk_mrr@5": round((1 + 1 / 2) / 4, 4),
        "chunk_mrr@20": round((1 + 1 / 2 + 1 / 6) / 4, 4),
    }
    assert chunk_summary([])["chunk_mrr@5"] == 0.0
    assert candidate_recall([True, False, True, True]) == 0.75
    assert candidate_recall([]) == 0.0


def test_the_comparator_reports_regressions_per_query() -> None:
    vector = {"c1": 3, "c2": 1, "c3": 6, "c4": None, "i1": 1, "i2": 2}
    candidate = {"c1": 7, "c2": 4, "c3": 9, "c4": None, "i1": 2, "i2": 3}

    found = regressions(vector, candidate, identifiers={"i1", "i2"})

    assert [(r.query_id, r.reason) for r in found] == [
        ("c1", "left the top 5"),
        ("i1", "identifier lost rank 1"),
    ]
    assert found[0].vector_rank == 3
    assert found[0].candidate_rank == 7


def test_improvements_and_moves_inside_the_top_5_are_not_regressions() -> None:
    vector = {"a": 4, "b": None, "c": 1}
    candidate = {"a": 1, "b": 2, "c": 5}

    assert regressions(vector, candidate, identifiers=set()) == []


def test_the_comparator_refuses_different_query_sets() -> None:
    with pytest.raises(ValueError, match="same query IDs"):
        regressions({"a": 1}, {"b": 1}, identifiers=set())


def test_the_rule_is_documented_with_its_arithmetic() -> None:
    assert "2*overlap >= min(chunk_lines, answer_lines)" in RELEVANCE_RULE

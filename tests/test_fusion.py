"""Phase 4, Step 2: Reciprocal Rank Fusion (pure; computed by hand)."""

from __future__ import annotations

import pytest

from src.errors import CandidateMismatchError, ConfigurationError
from src.retrieval.fusion import rrf

EQUAL = {"vector": 1.0, "bm25": 1.0}


def test_scores_and_order_match_a_hand_computation() -> None:
    fused = rrf({"vector": ["a", "b", "c"], "bm25": ["c", "a", "d"]}, k=60, weights=EQUAL)

    # a: 1/61 + 1/62 = 0.0325224...; c: 1/63 + 1/61 = 0.0322664...; b: 1/62; d: 1/63
    assert [f.node_id for f in fused] == ["a", "c", "b", "d"]
    assert fused[0].score == pytest.approx(1 / 61 + 1 / 62, rel=1e-15)
    assert fused[1].score == pytest.approx(1 / 63 + 1 / 61, rel=1e-15)
    assert fused[2].score == pytest.approx(1 / 62, rel=1e-15)
    assert fused[3].score == pytest.approx(1 / 63, rel=1e-15)
    assert fused[1].ranks == (("vector", 3), ("bm25", 1))
    assert fused[3].rank("vector") is None
    assert fused[3].rank("bm25") == 3


def test_weights_scale_each_branch() -> None:
    fused = rrf({"vector": ["a"], "bm25": ["b"]}, k=60, weights={"vector": 1.0, "bm25": 2.0})

    assert [f.node_id for f in fused] == ["b", "a"]
    assert fused[0].score == pytest.approx(2 / 61, rel=1e-15)


def test_equal_scores_break_by_the_best_rank_then_by_node_id() -> None:
    # zz: 1/(1+1) = 0.5 from bm25 rank 1; aa: 2/(1+3) = 0.5 from vector rank 3 (weight 2).
    by_rank = rrf(
        {"vector": ["v1", "v2", "aa"], "bm25": ["zz"]}, k=1, weights={"vector": 2.0, "bm25": 1.0}
    )
    scores = {f.node_id: f.score for f in by_rank}
    assert scores["zz"] == scores["aa"] == 0.5
    assert [f.node_id for f in by_rank].index("zz") < [f.node_id for f in by_rank].index("aa")

    # x and y: 1/61 + 1/62 each, best rank 1 each: node_id decides.
    by_id = rrf({"vector": ["y", "x"], "bm25": ["x", "y"]}, k=60, weights=EQUAL)
    assert [f.node_id for f in by_id] == ["x", "y"]
    assert by_id[0].score == by_id[1].score


def test_empty_branches_are_allowed() -> None:
    assert rrf({"vector": [], "bm25": []}, k=60, weights=EQUAL) == ()
    only = rrf({"vector": [], "bm25": ["a", "b"]}, k=60, weights=EQUAL)
    assert [(f.node_id, f.ranks) for f in only] == [
        ("a", (("vector", None), ("bm25", 1))),
        ("b", (("vector", None), ("bm25", 2))),
    ]


def test_the_union_is_deduplicated_by_node_id() -> None:
    fused = rrf({"vector": ["a", "b"], "bm25": ["b", "a"]}, k=60, weights=EQUAL)

    assert sorted(f.node_id for f in fused) == ["a", "b"]


def test_a_branch_that_repeats_an_id_is_refused() -> None:
    with pytest.raises(CandidateMismatchError, match="'bm25' branch returned a node ID twice"):
        rrf({"vector": ["a"], "bm25": ["b", "b"]}, k=60, weights=EQUAL)


@pytest.mark.parametrize("k", [0, -1, True, 2.5])
def test_k_must_be_a_positive_integer(k: object) -> None:
    with pytest.raises(ConfigurationError, match="RRF k"):
        rrf({"vector": ["a"], "bm25": []}, k=k, weights=EQUAL)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("weights", "match"),
    [
        ({"vector": 1.0}, "exactly the branches"),
        ({"vector": 1.0, "bm25": 1.0, "other": 1.0}, "exactly the branches"),
        ({"vector": 1.0, "bm25": 0.0}, "finite and > 0"),
        ({"vector": 1.0, "bm25": -1.0}, "finite and > 0"),
        ({"vector": 1.0, "bm25": float("inf")}, "finite and > 0"),
        ({"vector": 1.0, "bm25": float("nan")}, "finite and > 0"),
        ({"vector": 1.0, "bm25": True}, "must be a number"),
    ],
)
def test_weights_are_validated(weights: dict[str, float], match: str) -> None:
    with pytest.raises(ConfigurationError, match=match):
        rrf({"vector": ["a"], "bm25": ["b"]}, k=60, weights=weights)

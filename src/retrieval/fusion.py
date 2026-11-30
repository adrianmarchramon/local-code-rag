"""Phase 4, Step 2: Reciprocal Rank Fusion as a pure function (decision F4-P6).

``score(d) = sum over branches b of w_b / (k + rank_b(d))``, ranks from 1, a branch that does
not return ``d`` adds nothing. Only positions matter, so a cosine and a BM25 score never have
to share a scale. Ties break by fused score, then the best rank in any branch, then
``node_id``. Branches may be empty; a branch that repeats an ID is refused. ``k`` and the
weights are validated (they come from configuration). Weight tuning belongs to Steps 5-7:
the reranker scores the whole union, so the fused order only decides when it is off.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from src.errors import CandidateMismatchError, ConfigurationError


@dataclass(frozen=True, slots=True)
class Fused:
    """One fused candidate: its score and its 1-based rank per branch (None: not returned)."""

    node_id: str
    score: float
    ranks: tuple[tuple[str, int | None], ...]

    def rank(self, branch: str) -> int | None:
        for name, value in self.ranks:
            if name == branch:
                return value
        raise KeyError(branch)

    @property
    def best_rank(self) -> int:
        return min(value for _, value in self.ranks if value is not None)


def validate_fusion(k: int, weights: Mapping[str, float], branches: Sequence[str]) -> None:
    """``k`` a positive integer; one finite, positive weight per branch, no extra ones."""
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ConfigurationError("RRF k must be a positive integer.")
    if sorted(weights) != sorted(branches):
        raise ConfigurationError(
            f"RRF weights must name exactly the branches {sorted(branches)}, got {sorted(weights)}."
        )
    for name, weight in weights.items():
        if isinstance(weight, bool) or not isinstance(weight, int | float):
            raise ConfigurationError(f"RRF weight {name!r} must be a number.")
        if not (math.isfinite(weight) and weight > 0):
            raise ConfigurationError(f"RRF weight {name!r} must be finite and > 0.")


def rrf(
    branches: Mapping[str, Sequence[str]], *, k: int, weights: Mapping[str, float]
) -> tuple[Fused, ...]:
    """Fuse ranked ID lists (best first) into one list, best first (see the module doc)."""
    names = tuple(branches)
    validate_fusion(k, weights, names)
    ranks: dict[str, dict[str, int]] = {}
    for name in names:
        ids = branches[name]
        if len(set(ids)) != len(ids):
            raise CandidateMismatchError(f"the {name!r} branch returned a node ID twice.")
        for position, node_id in enumerate(ids, start=1):
            ranks.setdefault(node_id, {})[name] = position
    fused: list[Fused] = []
    for node_id, by_branch in ranks.items():
        score = 0.0
        for name in names:  # a fixed summation order: the same float in every process
            if name in by_branch:
                score += weights[name] / (k + by_branch[name])
        fused.append(Fused(node_id, score, tuple((n, by_branch.get(n)) for n in names)))
    return tuple(sorted(fused, key=lambda f: (-f.score, f.best_rank, f.node_id)))

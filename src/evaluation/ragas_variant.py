"""Phase 7, Step 5 (B3): a declared variant, injected and never adopted (owner's F7-P1).

A variant changes only what this allow-list names: ``mode``, ``top_n``, ``branch_top_k``,
``rrf_k`` and ``weights`` of :class:`src.retrieval.retriever.RetrievalSettings`, and
``context_tokens`` (the snippet budget) of :class:`src.generation.types.GenerationSettings`.
The model, ``num_ctx``, the seed, the deadlines and the output caps are refused. It is resolved
with ``dataclasses.replace`` on the configured values and reaches ``answer_question`` only
through ``settings=`` and ``retriever=`` (``build_retriever(..., settings=...)``): never through
the environment. The defaults (``baseline``) are the frozen configuration.

The code fingerprint does not see an injected retriever (measured in the preparation), so
:func:`effective_settings_sha256`, over a canonical JSON of the settings actually used, goes
into every record and into the resume header.

Declaring a variant's hypothesis and values, running it and comparing it are Step 6.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Final

from src.errors import ConfigurationError, InvalidQueryError
from src.evaluation.retrieval import is_valid_id

if TYPE_CHECKING:
    from src.generation.types import GenerationSettings
    from src.retrieval.retriever import RetrievalSettings

VARIANT_FORMAT: Final = "local-code-rag/ragas-variant"
VARIANT_VERSION: Final = 1
RETRIEVAL_FIELDS: Final = frozenset({"mode", "top_n", "branch_top_k", "rrf_k", "weights"})
GENERATION_FIELDS: Final = frozenset({"context_tokens"})
BASELINE_NAME: Final = "baseline"
_DOCUMENT_KEYS: Final = frozenset({"format", "version", "name", "retrieval", "generation"})


class VariantError(ConfigurationError):
    """A variant file breaks its format or names a field outside the allow-list (exit 10)."""


@dataclass(frozen=True, slots=True)
class VariantSpec:
    """A name and the overrides; empty overrides are the frozen defaults."""

    name: str
    retrieval: Mapping[str, object] = field(default_factory=dict)
    generation: Mapping[str, object] = field(default_factory=dict)

    @property
    def is_baseline(self) -> bool:
        return not self.retrieval and not self.generation


BASELINE: Final = VariantSpec(BASELINE_NAME)


def _positive_int(where: str, value: object) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise VariantError(f"{where} must be a positive integer")
    return value


def parse_variant(data: bytes) -> VariantSpec:
    """Strictly parse a variant file (allow-listed fields only; names fields, never values)."""
    try:
        raw: object = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise VariantError(f"the variant file is not UTF-8 JSON ({type(exc).__name__})") from None
    if not isinstance(raw, dict) or set(raw) != _DOCUMENT_KEYS:
        raise VariantError(f"the variant file must be an object with keys {sorted(_DOCUMENT_KEYS)}")
    if raw["format"] != VARIANT_FORMAT or raw["version"] != VARIANT_VERSION:
        raise VariantError(f"format must be {VARIANT_FORMAT!r} and version {VARIANT_VERSION}")
    name = raw["name"]
    if not is_valid_id(name) or name == BASELINE_NAME:
        raise VariantError("name must be an ID other than 'baseline'")
    retrieval, generation = raw["retrieval"], raw["generation"]
    if not isinstance(retrieval, dict) or not isinstance(generation, dict):
        raise VariantError("retrieval and generation must be objects")
    refused = sorted(set(retrieval) - RETRIEVAL_FIELDS) + sorted(
        set(generation) - GENERATION_FIELDS
    )
    if refused:
        raise VariantError(f"fields outside the allow-list: {refused}")
    if not retrieval and not generation:
        raise VariantError("a variant must change at least one field")
    return VariantSpec(name, dict(retrieval), dict(generation))


def resolve(spec: VariantSpec) -> tuple[RetrievalSettings, GenerationSettings]:
    """The settings actually used: the configured ones with the allow-listed overrides."""
    from src.generation.types import GenerationSettings
    from src.retrieval.retriever import RetrievalSettings, parse_mode

    retrieval = RetrievalSettings.from_config()
    changes: dict[str, object] = {}
    for key, value in spec.retrieval.items():
        if key == "mode":
            try:
                changes["mode"] = parse_mode(str(value))
            except InvalidQueryError:
                raise VariantError("retrieval.mode is not a known mode") from None
        elif key == "weights":
            if not isinstance(value, dict) or not all(
                isinstance(k, str) and isinstance(v, int | float) and not isinstance(v, bool)
                for k, v in value.items()
            ):
                raise VariantError("retrieval.weights must map branch names to numbers")
            changes["weights"] = tuple(sorted((k, float(v)) for k, v in value.items()))
        else:
            changes[key] = _positive_int(f"retrieval.{key}", value)
    generation = GenerationSettings.from_config()
    budget = spec.generation.get("context_tokens")
    if budget is not None:
        generation = dataclasses.replace(
            generation, context_tokens=_positive_int("generation.context_tokens", budget)
        )
    return dataclasses.replace(retrieval, **changes), generation  # type: ignore[arg-type]


def effective_settings(
    retrieval: RetrievalSettings, generation: GenerationSettings
) -> dict[str, object]:
    """The settings that decide an answer besides the code, as plain JSON values."""
    return {
        "retrieval": {
            "mode": retrieval.mode.value,
            "top_n": retrieval.top_n,
            "branch_top_k": retrieval.branch_top_k,
            "rrf_k": retrieval.rrf_k,
            "weights": [list(pair) for pair in retrieval.weights],
        },
        "generation": dataclasses.asdict(generation),
    }


def effective_settings_sha256(retrieval: RetrievalSettings, generation: GenerationSettings) -> str:
    canonical = json.dumps(
        effective_settings(retrieval, generation),
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

"""Phase 7, Step 3 (B1): the owner's RAGAS references, parsed strictly and checked by counts.

The owner writes ``eval/ragas_references.json`` (local, git-ignored; the synthetic example is
``eval/ragas_references.example.json``), blind, before any answer or score of Phase 7. It holds
one reference per answerable ``explain``/``identifier`` question of the generation golden file
(golden v2: 18 questions, 12 dev and 6 holdout), as a list of atomic sentences, and the
sha256 of the golden file it was written for. It never holds the questions: the code reads the
golden file at run time and joins the two by ID.

Nothing here prints or logs a reference or a question. Errors are :class:`ReferencesError`
with a fixed message that names the reference ID (or its position) and the field, never a
value; :func:`check_lines` returns counts and IDs only.

* :func:`parse_references` is pure, bytes in and frozen dataclasses out: format and version,
  exact keys, the golden sha256 shape, IDs, 1..:data:`MAX_SENTENCES` sentences per reference,
  each a single line of 1..:data:`MAX_SENTENCE_CHARS` characters with no control characters,
  no placeholder and no repeated sentence.
* :func:`eligible_questions` selects the questions RAGAS judges (owner's F7-P5).
* :func:`bind_references` checks the references against a parsed golden file: the sha256
  matches and every ID is an eligible question. Missing IDs are allowed (the owner may write
  them in two rounds) and reported; a run over IDs without a reference refuses to start.
* :func:`reference_text` is how the sentences become the single ``reference`` string that
  RAGAS reads: joined by one space, in the owner's order (``docs/decisions.md`` section 21).
"""

from __future__ import annotations

import hashlib
import json
import re
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Final

from src.errors import ReferencesError
from src.evaluation.generation_golden import GenerationGolden, GenerationQuestion
from src.evaluation.retrieval import is_placeholder, is_valid_id
from src.generation.types import AnswerMode

FORMAT: Final = "local-code-rag/ragas-references"
VERSION: Final = 1
ELIGIBLE_KINDS: Final = ("explain", "identifier")
MAX_SENTENCES: Final = 12
MAX_SENTENCE_CHARS: Final = 600
_DOCUMENT_KEYS: Final = frozenset({"format", "version", "golden_sha256", "references"})
_ENTRY_KEYS: Final = frozenset({"id", "sentences"})
_SHA256_RE: Final = re.compile(r"[0-9a-f]{64}")
# One line per sentence: C0/C1 controls (newline and tab included) and the Unicode line and
# paragraph separators are refused, so a sentence cannot smuggle a second one.
_CONTROL_RE: Final = re.compile("[\x00-\x1f\x7f-\x9f\u2028\u2029]")


@dataclass(frozen=True, slots=True)
class Reference:
    """One question's reference; the sentences never reach a ``repr``."""

    id: str
    sentences: tuple[str, ...] = field(repr=False)

    @property
    def text(self) -> str:
        return reference_text(self.sentences)


@dataclass(frozen=True, slots=True)
class References:
    """The parsed file: the golden sha256 it was written for, its entries and its own sha256."""

    golden_sha256: str
    entries: tuple[Reference, ...]
    sha256: str

    def by_id(self) -> dict[str, Reference]:
        return {entry.id: entry for entry in self.entries}


def reference_text(sentences: Sequence[str]) -> str:
    """The ``reference`` string RAGAS reads: the sentences joined by one space."""
    return " ".join(sentences)


def eligible_questions(golden: GenerationGolden) -> tuple[GenerationQuestion, ...]:
    """The answerable ``explain``/``identifier`` questions in explain mode, in file order."""
    return tuple(
        q
        for q in golden.questions
        if q.kind in ELIGIBLE_KINDS and q.mode is AnswerMode.EXPLAIN and not q.expect_abstention
    )


def _where(position: int, raw: object) -> str:
    if isinstance(raw, dict) and is_valid_id(raw.get("id")):
        return f"reference {raw['id']!r}"
    return f"reference #{position + 1}"


def _decode(data: bytes) -> Mapping[str, object]:
    try:
        document: object = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ReferencesError(
            f"the references file is not UTF-8 JSON ({type(exc).__name__})"
        ) from None
    if not isinstance(document, dict) or set(document) != _DOCUMENT_KEYS:
        raise ReferencesError(
            f"the references file must be an object with keys {sorted(_DOCUMENT_KEYS)}"
        )
    if document["version"] != VERSION or isinstance(document["version"], bool):
        raise ReferencesError(f"version must be {VERSION}")
    if document["format"] != FORMAT:
        raise ReferencesError(f"format must be {FORMAT!r}")
    sha = document["golden_sha256"]
    if not isinstance(sha, str) or not _SHA256_RE.fullmatch(sha):
        raise ReferencesError("golden_sha256 must be a 64-character lowercase hex sha256")
    return document


def _sentences(where: str, raw: object) -> tuple[str, ...]:
    if not isinstance(raw, list) or not raw:
        raise ReferencesError(f"{where}: sentences must be a non-empty list")
    if len(raw) > MAX_SENTENCES:
        raise ReferencesError(f"{where}: sentences has more than {MAX_SENTENCES} items")
    out: list[str] = []
    for index, sentence in enumerate(raw):
        at = f"{where}: sentences[{index}]"
        if not isinstance(sentence, str) or not sentence.strip():
            raise ReferencesError(f"{at} must be a non-empty string")
        if len(sentence) > MAX_SENTENCE_CHARS:
            raise ReferencesError(f"{at} is longer than {MAX_SENTENCE_CHARS} characters")
        if _CONTROL_RE.search(sentence):
            raise ReferencesError(f"{at} must be one line without control characters")
        if sentence != sentence.strip():
            raise ReferencesError(f"{at} has leading or trailing whitespace")
        if is_placeholder(sentence):
            raise ReferencesError(f"{at} looks like a template placeholder")
        if sentence in out:
            raise ReferencesError(f"{at} repeats an earlier sentence")
        out.append(sentence)
    return tuple(out)


def parse_references(data: bytes) -> References:
    """Strictly parse the owner's file; :class:`ReferencesError` names ID and field only."""
    document = _decode(data)
    raw_entries = document["references"]
    if not isinstance(raw_entries, list) or not raw_entries:
        raise ReferencesError("references must be a non-empty list")
    entries: list[Reference] = []
    seen: set[str] = set()
    for position, raw in enumerate(raw_entries):
        where = _where(position, raw)
        if not isinstance(raw, dict):
            raise ReferencesError(f"{where}: must be an object")
        unknown = sorted(set(raw) - _ENTRY_KEYS)
        missing = sorted(_ENTRY_KEYS - set(raw))
        if unknown or missing:
            raise ReferencesError(f"{where}: unknown keys {unknown}, missing keys {missing}")
        if not is_valid_id(raw["id"]):
            raise ReferencesError(f"{where}: id must match [A-Za-z0-9][A-Za-z0-9_.-]{{0,63}}")
        if raw["id"] in seen:
            raise ReferencesError(f"{where}: id is repeated")
        seen.add(raw["id"])
        entries.append(Reference(raw["id"], _sentences(where, raw["sentences"])))
    return References(
        str(document["golden_sha256"]), tuple(entries), hashlib.sha256(data).hexdigest()
    )


def bind_references(references: References, golden: GenerationGolden) -> dict[str, Reference]:
    """The references by ID, checked against ``golden`` (sha256 and eligible IDs)."""
    if references.golden_sha256 != golden.sha256:
        raise ReferencesError(
            "golden_sha256 does not match the golden file: the references were written for "
            "another version of the questions"
        )
    allowed = {q.id for q in eligible_questions(golden)}
    known = {q.id for q in golden.questions}
    for entry in references.entries:
        if entry.id not in known:
            raise ReferencesError(f"reference {entry.id!r}: id is not in the golden file")
        if entry.id not in allowed:
            raise ReferencesError(
                f"reference {entry.id!r}: id is not an answerable explain/identifier question"
            )
    return references.by_id()


def missing_ids(references: Mapping[str, Reference], golden: GenerationGolden) -> list[str]:
    """Eligible question IDs without a reference, in file order."""
    return [q.id for q in eligible_questions(golden) if q.id not in references]


def check_lines(references: References, golden: GenerationGolden) -> tuple[list[str], bool]:
    """Counts and IDs only (never a sentence or a question); ``ok`` False on any mismatch."""
    eligible = eligible_questions(golden)
    sha_ok = references.golden_sha256 == golden.sha256
    lines = [f"golden_sha256 matches the golden file: {'yes' if sha_ok else 'no'}"]
    if not sha_ok:
        lines.append("RESULT: FAIL (the references were written for another golden file)")
        return lines, False
    bound = bind_references(references, golden)
    have = [q for q in eligible if q.id in bound]
    lines.append(f"references {len(have)} of {len(eligible)} eligible questions")
    for name, values in (
        ("split", ("dev", "holdout")),
        ("lang", ("en", "es")),
        ("kind", ELIGIBLE_KINDS),
    ):
        parts = []
        for value in values:
            total = sum(1 for q in eligible if getattr(q, name) == value)
            done = sum(1 for q in have if getattr(q, name) == value)
            parts.append(f"{value} {done}/{total}")
        lines.append(f"  by {name}: " + ", ".join(parts))
    counts = [len(bound[q.id].sentences) for q in have]
    if counts:
        lines.append(
            f"  sentences per reference: min {min(counts)}, "
            f"median {statistics.median(counts):g}, max {max(counts)}"
        )
    absent = missing_ids(bound, golden)
    lines.append(f"  missing IDs ({len(absent)}): {', '.join(absent) if absent else 'none'}")
    lines.append(
        "RESULT: OK (complete)"
        if not absent
        else f"RESULT: OK (partial: {len(absent)} eligible questions have no reference yet)"
    )
    return lines, True

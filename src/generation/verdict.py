"""Phase 5, Steps 3-5 (B4): what the answer is worth, as pure functions over its text.

* **Abstention** (P5, G5): the reply starts with ``INSUFFICIENT_CONTEXT``, allowing only
  leading whitespace and Markdown adornments. The marker anywhere else is not an
  abstention: the answer stands, with a "misplaced marker" warning (owner's Gate 1).
* **Citations** (P7, D9): ``[n]``, ``[n][m]`` and ``[n, m]`` in the prose. Fenced code
  (closed or not), inline code and indexing such as ``items[0]`` are ignored. Valid means
  ``1 <= n <= k`` for the ``k`` snippets the model saw; numbers are kept once, in order of
  appearance.
* **Sources** come from the prompt's snippet metadata, never from the model's text: the
  Phase 6 fields (``file_path``, ``symbol``, ``start_line``, ``end_line``, ``score``) plus
  the additive ``n`` and ``cited``.
* **Python** (P6, D10): fenced blocks labelled ``python``/``py``/``python3`` are dedented
  and parsed with :func:`ast.parse`; nothing is ever executed, evaluated or imported.
  Other blocks are "not checked"; a block that does not parse is a warning, not an error.
* **Verdict**: ``answered`` or ``abstained`` plus typed warnings (cut, no citations,
  invalid citations, Python that does not parse, no code block in code mode, misplaced
  marker). An abstention never counts as "no citations" and leaves every source uncited.
  The visible wording of the warnings belongs to Step 6.
"""

from __future__ import annotations

import ast
import enum
import re
import textwrap
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Final, TypedDict

from src.generation.prompt import ABSTAIN_MARKER
from src.generation.types import DONE_LENGTH, AnswerMode, Completion, Prompt

PYTHON_LABELS: Final = frozenset({"python", "py", "python3"})
# One character class, no nested quantifiers: linear on any model output (a reply that
# opens with a long rule of "-" or "#" must not backtrack exponentially).
# What may precede the marker: whitespace and Markdown adornments (shared with render.py).
MARKER_ADORNMENTS: Final = r"\s#>*_`~\-"
# Not followed by a letter or digit, nor by "_" + letter or digit (INSUFFICIENT_CONTEXT_FLAG).
MARKER_END: Final = r"(?![A-Za-z0-9]|_[A-Za-z0-9])"
# The leading marker is tolerant (candidate 2, owner's decision): any letter case, and "_" or a
# space between the words. The misplaced-marker check below stays strict, so the words
# "insufficient context" in a sentence are never a warning.
MARKER_PATTERN: Final = r"INSUFFICIENT[_ ]CONTEXT"
_LEADING_MARKER: Final = re.compile(
    rf"\A[{MARKER_ADORNMENTS}]*{MARKER_PATTERN}{MARKER_END}", re.IGNORECASE
)
_CITATION: Final = re.compile(r"\[(\d{1,4}(?:\s*,\s*\d{1,4})*)\]")
# Any indentation (fences inside nested list items count as code here).
_FENCE_OPEN: Final = re.compile(r"^\s*(`{3,}|~{3,})(.*)$")
_INLINE_CODE: Final = re.compile(r"(`+)(?!`).*?(?<!`)\1(?!`)", re.S)
# Indexing: "[n]" right after an identifier, a call, a string or another subscript.
_INDEXING_BEFORE: Final = re.compile(r"[A-Za-z0-9_)\]\"'.]")


class AnswerStatus(enum.StrEnum):
    ANSWERED = "answered"
    ABSTAINED = "abstained"


class VerdictWarning(enum.StrEnum):
    CUT = "cut"  # done_reason "length": the answer may have lost its end or its citations
    NO_CITATIONS = "no_citations"
    INVALID_CITATIONS = "invalid_citations"
    PYTHON_UNPARSABLE = "python_unparsable"
    NO_CODE_BLOCK = "no_code_block"  # code mode, answered, and no fenced block at all
    MISPLACED_MARKER = "misplaced_marker"


class Source(TypedDict):
    """One snippet the model saw; the first five keys are Phase 6's ``Source``."""

    file_path: str
    symbol: str | None
    start_line: int
    end_line: int
    score: float | None
    n: int
    cited: bool


@dataclass(frozen=True, slots=True)
class CodeBlock:
    label: str
    body: str = field(repr=False)
    closed: bool


@dataclass(frozen=True, slots=True)
class Citations:
    valid: tuple[int, ...]
    invalid: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class PythonCheck:
    checked: int
    failed: int
    unchecked: int


@dataclass(frozen=True, slots=True)
class Verdict:
    status: AnswerStatus
    warnings: tuple[VerdictWarning, ...]
    citations: Citations
    sources: tuple[Source, ...] = field(repr=False)
    python: PythonCheck
    complete: bool


def split_code(text: str) -> tuple[str, tuple[CodeBlock, ...]]:
    """The prose with fenced blocks blanked out, and the blocks (an open fence runs to the end)."""
    prose: list[str] = []
    blocks: list[CodeBlock] = []
    lines = text.split("\n")
    i = 0
    while i < len(lines):
        opened = _FENCE_OPEN.match(lines[i])
        # A backtick fence's info string has no backticks: "```x``` text" is inline code.
        if opened is None or (opened.group(1)[0] == "`" and "`" in opened.group(2)):
            prose.append(lines[i])
            i += 1
            continue
        run, info = opened.group(1), opened.group(2).strip()
        body: list[str] = []
        i += 1
        closed = False
        while i < len(lines):
            stripped = lines[i].strip()
            if stripped and set(stripped) == {run[0]} and len(stripped) >= len(run):
                closed = True
                i += 1
                break
            body.append(lines[i])
            i += 1
        label = info.split()[0].lower() if info else ""
        blocks.append(CodeBlock(label, "\n".join(body), closed))
        prose.append("")
    return "\n".join(prose), tuple(blocks)


def detect_abstention(text: str) -> tuple[bool, bool]:
    """(abstained, misplaced): the marker at the start, or somewhere else."""
    if _LEADING_MARKER.match(text):
        return True, False
    return False, ABSTAIN_MARKER in text


def parse_citations(text: str, snippets: int) -> Citations:
    """Citations in the prose (see the module docstring), valid against ``snippets``."""
    prose, _ = split_code(text)
    prose = _INLINE_CODE.sub(lambda m: " " * len(m.group(0)), prose)
    seen: list[int] = []
    previous_end = -1
    previous_was_citation = False
    for match in _CITATION.finditer(prose):
        before = prose[match.start() - 1] if match.start() > 0 else ""
        if before == "]" and match.start() == previous_end:
            is_citation = previous_was_citation  # [n][m] chains keep the first one's nature
        else:
            is_citation = not _INDEXING_BEFORE.fullmatch(before or " ")
        previous_end, previous_was_citation = match.end(), is_citation
        if is_citation:
            for number in (int(part) for part in match.group(1).split(",")):
                if number not in seen:
                    seen.append(number)
    valid = tuple(n for n in seen if 1 <= n <= snippets)
    invalid = tuple(n for n in seen if not 1 <= n <= snippets)
    return Citations(valid, invalid)


def check_python(blocks: Sequence[CodeBlock]) -> PythonCheck:
    """Parse the Python blocks with ``ast`` (never executed); count the rest as unchecked."""
    checked = failed = 0
    for block in blocks:
        if block.label not in PYTHON_LABELS:
            continue
        checked += 1
        try:
            ast.parse(textwrap.dedent(block.body))
        except (SyntaxError, ValueError, RecursionError):
            failed += 1
    return PythonCheck(checked, failed, len(blocks) - checked)


def build_sources(prompt: Prompt, cited: Sequence[int]) -> tuple[Source, ...]:
    """The snippets the model saw, in ``[n]`` order, from metadata only."""
    marked = set(cited)
    return tuple(
        Source(
            file_path=s.file_path,
            symbol=s.symbol,
            start_line=s.start_line,
            end_line=s.end_line,
            score=None if s.score is None else round(s.score, 3),
            n=s.n,
            cited=s.n in marked,
        )
        for s in prompt.snippets
    )


def judge(prompt: Prompt, completion: Completion) -> Verdict:
    """The status, warnings, citations, sources and Python check of one answer."""
    text = completion.text
    abstained, misplaced = detect_abstention(text)
    citations = parse_citations(text, len(prompt.snippets))
    _, blocks = split_code(text)
    python = check_python(blocks)
    warnings: list[VerdictWarning] = []
    if completion.done_reason == DONE_LENGTH:
        warnings.append(VerdictWarning.CUT)
    if not abstained:
        if misplaced:
            warnings.append(VerdictWarning.MISPLACED_MARKER)
        if not citations.valid:
            warnings.append(VerdictWarning.NO_CITATIONS)
        if prompt.mode is AnswerMode.CODE and not blocks:
            warnings.append(VerdictWarning.NO_CODE_BLOCK)
    if citations.invalid:
        warnings.append(VerdictWarning.INVALID_CITATIONS)
    if python.failed:
        warnings.append(VerdictWarning.PYTHON_UNPARSABLE)
    return Verdict(
        status=AnswerStatus.ABSTAINED if abstained else AnswerStatus.ANSWERED,
        warnings=tuple(warnings),
        citations=citations,
        sources=build_sources(prompt, () if abstained else citations.valid),
        python=python,
        complete=completion.is_complete,
    )

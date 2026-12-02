"""Phase 5, Step 6 (B2): how an answer is shown, as pure functions (no I/O, no logging).

``Answer.text`` is the only thing Phase 6 shows (with ``st.markdown``), so the model's text
reaches it through :class:`MarkdownGuard` and is followed by a deterministic footer
(owner's Steps 6-8 Gate 1):

* **Abstention** (G5): a leading ``INSUFFICIENT_CONTEXT`` (the verdict's own rule: any case,
  ``_`` or a space between the words) becomes :data:`ABSTAIN_NOTICE`; the model's explanation
  is kept.
* **Images**: outside fenced code, ``![`` becomes ``!\\[``, so rendering never fetches a URL.
  Inline code spans are not tracked: they are escaped too (conservative).
* **Link reference definitions**: outside fenced code, a ``[`` that opens a line (after
  spaces and container markers such as ``>``, ``-`` or ``1.``) becomes ``\\[`` when the line
  can be a definition: its label closes with ``]:``, or does not close on that line (a label
  may continue on the next one). So ``[1]: https://…`` can neither hide text nor turn the
  citations into links, while a citation such as ``[1]`` or ``[1] text`` on its own line is
  left untouched (owner's Gate 2 follow-up).
* **Fences** follow CommonMark (at most 3 spaces of indentation): a deeper fence is treated as
  prose and escaped (the safe direction). An answer cut inside a fence gets it closed before
  the footer.

The guard is a state filter: feeding a text in any split gives the same output as feeding it
whole, so streaming and ``Answer.text`` agree. It holds back only what may still become one
of the patterns above (the opening of the answer, a ``!`` at the end of a chunk, the start
of a line).

The footer: one text per :class:`VerdictWarning`, the ``[n] `path:start-end``` legend of the
snippets the model saw (citations kept in the text, owner's choice), and the number of
snippets the budget omitted. Fixed texts are in English (owner's choice: no language
detector). Paths sit in code spans that survive backticks and never form a ``[n]: …`` line.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Final

from src.generation.prompt import ABSTAIN_MARKER
from src.generation.verdict import (
    MARKER_ADORNMENTS,
    MARKER_PATTERN,
    Source,
    Verdict,
    VerdictWarning,
)

ABSTAIN_NOTICE: Final = "**Not found in the indexed code.**"
NO_RESULTS_TEXT: Final = (
    f"{ABSTAIN_NOTICE} No snippet of the index matched this question and its filters, so "
    "no answer was generated.\n"
)
WARNING_TEXTS: Final[Mapping[VerdictWarning, str]] = {
    VerdictWarning.CUT: (
        "The answer was cut off before it finished (output limit): it may be incomplete "
        "and miss citations."
    ),
    VerdictWarning.NO_CITATIONS: "The answer cites no snippet: treat it as unverified.",
    VerdictWarning.INVALID_CITATIONS: (
        "The answer cites snippet numbers the model was not shown: {numbers}."
    ),
    VerdictWarning.PYTHON_UNPARSABLE: (
        "A Python block does not parse: the code is not usable as written."
    ),
    VerdictWarning.NO_CODE_BLOCK: "Code was requested, but the answer has no code block.",
    VerdictWarning.MISPLACED_MARKER: (
        "The answer also says that the snippets lack the answer: check it against the sources."
    ),
}

_ADORNMENTS: Final = re.compile(rf"[{MARKER_ADORNMENTS}]*")
_ALNUM: Final = re.compile(r"[A-Za-z0-9]")
_MARKER: Final = re.compile(MARKER_PATTERN, re.IGNORECASE)  # the verdict's tolerant marker
# After the marker: closing adornments, then an optional ":" "." "-" or dash, with spaces.
_TAIL: Final = re.compile(r"[*_`~]*[ \t]*[:.\-\u2013\u2014]?[ \t]*")
_FENCE_OPEN: Final = re.compile(r" {0,3}(`{3,}|~{3,})")
_FENCE_PARTIAL: Final = re.compile(r" {0,3}(?:`{0,2}|~{0,2})")
# Container markers that may precede a link reference definition: quotes and list items.
_PREFIX: Final = re.compile(r"(?:[ \t]*(?:>|[-*+][ \t]|\d{1,9}[.)][ \t]))*[ \t]*")
_PREFIX_PARTIAL: Final = re.compile(
    r"(?:[ \t]*(?:>|[-*+][ \t]|\d{1,9}[.)][ \t]))*[ \t]*(?:[-*+]|\d{1,9}[.)]?)?"
)
_START, _TAIL_PHASE, _BODY = "start", "tail", "body"


def _end(pattern: re.Pattern[str], text: str) -> int:
    """Where ``pattern`` stops matching at the start of ``text`` (0 when it does not)."""
    match = pattern.match(text)
    return 0 if match is None else match.end()


_Step = tuple[str, int] | None  # (emitted, consumed), or None to wait for more text


def _label_end(line: str, start: int) -> int:
    """The index of the first unescaped ``]`` at or after ``start`` in ``line``, or -1."""
    index = line.find("]", start)
    while index >= 0:
        backslashes = len(line[start:index]) - len(line[start:index].rstrip("\\"))
        if backslashes % 2 == 0:
            return index
        index = line.find("]", index + 1)
    return -1


class MarkdownGuard:
    """The stateful filter of the module docstring: ``feed()`` chunks, then ``finish()``."""

    def __init__(self) -> None:
        self._pending = ""
        self._phase = _START
        self._line_start = True
        self._fence: tuple[str, int] | None = None
        self.marker_replaced = False

    def feed(self, chunk: str) -> str:
        """The text that can be emitted now (possibly empty)."""
        self._pending += chunk
        return self._drain(final=False)

    def finish(self) -> str:
        """Everything still held, decided as the end of the text."""
        return self._drain(final=True)

    def closing_fence(self) -> str:
        """A line closing a fence left open (an answer cut inside code), or ``""``."""
        if self._fence is None:
            return ""
        char, length = self._fence
        return "\n" + char * length + "\n"

    def _drain(self, *, final: bool) -> str:
        out: list[str] = []
        while self._pending:
            step = self._step(final=final)
            if step is None:
                break
            emitted, consumed = step
            out.append(emitted)
            self._pending = self._pending[consumed:]
        return "".join(out)

    def _step(self, *, final: bool) -> _Step:
        if self._phase == _START:
            return self._start(final=final)
        if self._phase == _TAIL_PHASE:
            return self._tail(final=final)
        if self._line_start:
            return self._line_head(final=final)
        return self._inline(final=final)

    def _start(self, *, final: bool) -> _Step:
        pending = self._pending
        rest = pending[_end(_ADORNMENTS, pending) :]
        size = len(ABSTAIN_MARKER)
        # A prefix of the marker in any case, with "_" or a space between the words.
        partial = len(rest) < size and ABSTAIN_MARKER.startswith(rest.upper().replace(" ", "_"))
        if (rest == "" or partial) and not final:
            return None
        if len(rest) >= size and _MARKER.fullmatch(rest[:size]):
            after = rest[size:]
            if not final and after in ("", "_"):
                return None
            blocked = bool(_ALNUM.match(after[:1])) or (
                after[:1] == "_" and bool(_ALNUM.match(after[1:2]))
            )
            if not blocked:
                self._phase = _TAIL_PHASE
                self.marker_replaced = True
                return ABSTAIN_NOTICE, len(pending) - len(after)
        self._phase = _BODY
        return "", 0

    def _tail(self, *, final: bool) -> _Step:
        pending = self._pending
        consumed = _end(_TAIL, pending)
        if consumed == len(pending) and not final:
            return None
        rest = pending[consumed:]
        self._phase = _BODY
        self._line_start = False
        return (" " if rest and rest[0] not in "\r\n" else ""), consumed

    def _line_head(self, *, final: bool) -> _Step:
        pending = self._pending
        newline = pending.find("\n")
        line = pending if newline < 0 else pending[:newline]
        whole = newline >= 0 or final  # the line's end is known
        if self._fence is not None:
            char, length = self._fence
            closer = re.compile(rf" {{0,3}}{re.escape(char)}*[ \t]*")
            if closer.fullmatch(line):  # it could still close the fence
                if not whole:
                    return None
                if re.fullmatch(rf" {{0,3}}{re.escape(char)}{{{length},}}[ \t]*", line):
                    self._fence = None
                return self._emit_line(newline)
            self._line_start = False  # a code line: verbatim to its newline
            return "", 0
        opened = _FENCE_OPEN.match(line)
        if not whole and (opened is not None or _FENCE_PARTIAL.fullmatch(line)):
            return None
        if opened is not None:
            run, info = opened.group(1), line[opened.end() :]
            if run[0] == "~" or "`" not in info:
                self._fence = (run[0], len(run))
                return self._emit_line(newline)
        if not whole and _PREFIX_PARTIAL.fullmatch(line):
            return None
        prefix = _end(_PREFIX, line)
        if line[prefix : prefix + 1] == "[":
            close = _label_end(line, prefix + 1)
            if close < 0 or close + 1 == len(line):
                if not whole:
                    return None  # the label's end, or the character after it, is still to come
                definition = close < 0  # an unclosed label may continue on the next line
            else:
                definition = line[close + 1] == ":"
            self._line_start = False
            if definition:
                return line[:prefix] + "\\[", prefix + 1
            return line[:prefix], prefix
        self._line_start = False
        return line[:prefix], prefix

    def _emit_line(self, newline: int) -> tuple[str, int]:
        end = len(self._pending) if newline < 0 else newline + 1
        self._line_start = newline >= 0
        return self._pending[:end], end

    def _inline(self, *, final: bool) -> _Step:
        pending = self._pending
        if self._fence is not None:
            newline = pending.find("\n")
            if newline < 0:
                return pending, len(pending)
            self._line_start = True
            return pending[: newline + 1], newline + 1
        out: list[str] = []
        index = 0
        while index < len(pending):
            char = pending[index]
            if char == "\n":
                out.append(char)
                index += 1
                self._line_start = True
                break
            if char == "!" and index + 1 == len(pending) and not final:
                break  # a "!" ending the chunk may open an image
            if char == "!" and pending[index + 1 : index + 2] == "[":
                out.append("!\\[")
                index += 2
                continue
            out.append(char)
            index += 1
        return None if index == 0 else ("".join(out), index)


def guard_markdown(text: str) -> tuple[str, bool]:
    """The whole text through a fresh :class:`MarkdownGuard`: (output, marker replaced)."""
    guard = MarkdownGuard()
    output = guard.feed(text) + guard.finish()
    return output + guard.closing_fence(), guard.marker_replaced


def _one_line(text: str) -> str:
    """Every control character escaped, newlines and tabs included (one legend line)."""
    return "".join(char if char.isprintable() else f"\\x{ord(char):02x}" for char in text)


def code_span(text: str) -> str:
    """A Markdown code span of ``text`` that survives any backtick run inside it."""
    longest = max((len(run) for run in re.findall(r"`+", text)), default=0)
    fence = "`" * (longest + 1)
    pad = " " if longest or text[:1] == " " or text[-1:] == " " else ""
    return f"{fence}{pad}{text}{pad}{fence}"


def warning_text(warning: VerdictWarning, invalid: Sequence[int] = ()) -> str:
    """The visible text of one warning (the invalid numbers for ``invalid_citations``)."""
    numbers = ", ".join(f"[{n}]" for n in invalid) or "none"
    return WARNING_TEXTS[warning].format(numbers=numbers)


def source_legend(sources: Sequence[Source]) -> list[str]:
    """One list item per snippet the model saw, in ``[n]`` order, marking the cited ones."""
    lines = []
    for source in sources:
        where = f"{source['file_path']}:{source['start_line']}-{source['end_line']}"
        mark = "cited" if source["cited"] else "not cited"
        lines.append(f"- [{source['n']}] {code_span(_one_line(where))} ({mark})")
    return lines


def footer(verdict: Verdict, omitted: int) -> str:
    """The deterministic footer that follows the model's text in ``Answer.text``."""
    lines = ["", "", "---", ""]
    if verdict.warnings:
        lines.append("Warnings:")
        lines += [f"- {warning_text(w, verdict.citations.invalid)}" for w in verdict.warnings]
        lines.append("")
    if verdict.sources:
        lines.append("Sources (the snippets the model saw):")
        lines += source_legend(verdict.sources)
    else:
        lines.append("Sources: none.")
    if omitted:
        noun = "snippet" if omitted == 1 else "snippets"
        lines += ["", f"Omitted by the context budget: {omitted} retrieved {noun}."]
    return "\n".join(lines) + "\n"

"""Phase 6, Step 5: what the chat shows, as pure functions (no Streamlit, no I/O).

Honesty rules (owner's F6-P6, policy 7):

* code mode is **experimental** ("may not run: review it before use");
* any warning makes an answer **unverified**;
* ``is_complete`` false, a cut stream or an error after the first piece make it **incomplete**;
* an abstention ("not found in the indexed code") is information, not an error.

The answer text is Phase 5's ``Answer.text`` as is (already guarded: images, link reference
definitions and special tokens neutralized); the app shows it with
``st.markdown(..., unsafe_allow_html=False)`` and nothing else goes through Markdown. Sources
come from the structured ``sources``, never parsed from the text, and are plain text: a path or
a symbol is repository data, and a backtick or ``![`` in it must stay literal. Error texts are
fixed and keyed by the API's ``code``; the server's message is never shown.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, Literal

from api_client import Result, Source

LabelKind = Literal["experimental", "unverified", "incomplete", "abstained"]

EXPERIMENTAL: Final = "Experimental: code mode may not run. Review it before use."
UNVERIFIED: Final = "Unverified: the checks flagged this answer (see the notes below it)."
INCOMPLETE: Final = "Incomplete: the answer did not finish. Do not rely on it."
ABSTAINED: Final = "Not found in the indexed code: the assistant did not answer."
INDEPENDENT: Final = (
    "Each question is answered on its own: the assistant does not remember earlier messages."
)
FIRST_WORDS: Final = (
    "Answers are generated locally: the first words can take one to two minutes while the "
    "model reads the snippets."
)
WARNINGS: Final = {
    "cut": "The answer hit the output limit.",
    "no_citations": "The answer cites no snippet.",
    "invalid_citations": "The answer cites snippets the model was not shown.",
    "python_unparsable": "A Python block does not parse.",
    "no_code_block": "Code was asked for, but the answer has no code block.",
    "misplaced_marker": "The answer mixes an abstention marker into the text.",
}
UNKNOWN_WARNING: Final = "The checks raised a warning."
ERRORS: Final = {
    "QUEUE_FULL": "The assistant is busy and its queue is full. Try again in a moment.",
    "INDEXING": "The index is being rebuilt. Try again in a moment.",
    "DEGRADED": "The service stopped answering after a blocked connection. Restart it.",
    "INDEX_STALE": "The index is out of date. Restart the API (after `make index`).",
    "OLLAMA_UNAVAILABLE": "The local model server is not reachable.",
    "MODEL_NOT_FOUND": "The local model is not installed.",
    "GENERATION_TIMEOUT": "The local model did not finish in time.",
    "CONTEXT_BUDGET": "The question is too long, or the snippets do not fit the context.",
    "INVALID_RESPONSE": "The local model returned an invalid response.",
    "USAGE": "The question or its options are not valid.",
    "INVALID_REQUEST": "The question or its options are not valid.",
    "EXTERNAL_NETWORK": "A connection outside this machine was blocked.",
}
UNKNOWN_ERROR: Final = "The assistant could not answer this question."
UNAVAILABLE: Final = "The API is not reachable. Start it with `make api`."
CUT_NOTICE: Final = "The connection ended before the answer was complete."
INTERRUPTED: Final = (
    "No answer: the page re-ran while it was being written (a setting changed or a button was "
    "pressed), and the request was cancelled. Ask again to get one."
)
NO_SYMBOL: Final = "(no symbol)"
CITED_NOTE: Final = (
    "Listed: every snippet the model was shown. Cited: the answer refers to it as [n]. A "
    "citation points at where to check; it does not prove the statement."
)


@dataclass(frozen=True, slots=True)
class Label:
    kind: LabelKind
    text: str


def labels(mode: str, result: Result | None, *, cut: bool) -> list[Label]:
    """The labels an answer carries (see the module docstring)."""
    found: list[Label] = []
    if mode == "code":
        found.append(Label("experimental", EXPERIMENTAL))
    if result is not None and result.status == "abstained":
        found.append(Label("abstained", ABSTAINED))
    if result is not None and result.warnings:
        found.append(Label("unverified", UNVERIFIED))
    if cut or result is None or not result.is_complete:
        found.append(Label("incomplete", INCOMPLETE))
    return found


def warning_texts(result: Result) -> list[str]:
    return [WARNINGS.get(w, UNKNOWN_WARNING) for w in result.warnings]


def error_text(code: str) -> str:
    return ERRORS.get(code, UNKNOWN_ERROR)


def _plain(value: str) -> str:
    """Repository text shown verbatim, on one line (control characters made visible)."""
    return "".join(ch if ch.isprintable() else f"\\x{ord(ch):02x}" for ch in value)


def source_lines(sources: Sequence[Source]) -> list[str]:
    """One plain-text line per snippet the model saw: [n], cited or not, path, symbol, lines.

    A snippet without a symbol (module-level code, configuration, prose) shows
    :data:`NO_SYMBOL`; the retrieval score is never shown (``None`` in the default mode).
    """
    lines = []
    for s in sources:
        mark = "cited" if s.cited else "not cited"
        symbol = _plain(s.symbol) if s.symbol else NO_SYMBOL
        lines.append(
            f"[{s.n}] {mark:<9}  {_plain(s.file_path)}  {symbol}  lines {s.start_line}-{s.end_line}"
        )
    return lines


def sources_title(sources: Sequence[Source]) -> str:
    """The panel's title: what the model saw and what the answer cites, never "verified"."""
    cited = sum(1 for s in sources if s.cited)
    noun = "snippet" if len(sources) == 1 else "snippets"
    return f"What the model saw: {len(sources)} {noun}, {cited} cited"


def progress_text(stage: str, elapsed_s: float, position: int) -> str:
    seconds = int(elapsed_s)
    if position > 0:
        ahead = "1 question" if position == 1 else f"{position} questions"
        return f"Waiting: {ahead} ahead ({seconds} s)."
    if stage == "retrieving":
        return f"Searching the indexed code ({seconds} s)."
    if stage == "generating":
        return f"The local model is reading the snippets and writing ({seconds} s)."
    return f"Starting ({seconds} s)."


def status_lines(
    model: str, retrieval_mode: str, generation: str, nodes: int, current: bool
) -> list[str]:
    return [
        f"Model: {_plain(model)}",
        f"Retrieval: {_plain(retrieval_mode)}",
        f"Index: {_plain(generation)} ({nodes} chunks, {'current' if current else 'OUT OF DATE'})",
    ]

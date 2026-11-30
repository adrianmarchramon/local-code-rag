"""Phase 4, Step 2: the code-aware tokenizer of the lexical branch (stdlib only).

Words are Unicode ``\\w+`` runs of the NFC-normalized text, so ``/``, ``.``, ``-`` and spaces
separate them (``src/auth.py`` is ``src``, ``auth``, ``py``). Each occurrence of a word
contributes its *distinct* forms, in this order (decision F4-P5):

1. the exact word, with its case (``MAX_RETRIES``);
2. the word in lowercase (``max_retries``);
3. its snake_case / camelCase subtokens in lowercase (``max``, ``retries``).

Subtokens split on ``_`` and on case changes (``getUserID`` -> ``get``, ``user``, ``id``;
``HTTPServer`` -> ``http``, ``server``), never between letters and digits (``sha256``,
``utf8`` stay whole). No stemming, no stopwords. Outputs are tuples in text order; nothing
iterates a set, so the order never depends on ``PYTHONHASHSEED``.

The document *length* BM25 normalizes by is the number of source words, not of forms
(owner-approved policy): a long identifier is not a longer document.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Final, Protocol

WORD: Final = re.compile(r"\w+")


class TermTokenizer(Protocol):
    """What BM25 needs from a tokenizer (injectable)."""

    def document_terms(self, text: str) -> tuple[str, ...]:
        """Every form of every word occurrence, in text order (repeats kept: they are tf)."""
        ...

    def query_terms(self, text: str) -> tuple[str, ...]:
        """The distinct forms of the query, in order of first appearance (each counts once)."""
        ...

    def source_length(self, text: str) -> int:
        """The number of source words (the BM25 document length)."""
        ...


def words(text: str) -> tuple[str, ...]:
    """The source words of ``text`` after NFC normalization."""
    return tuple(WORD.findall(unicodedata.normalize("NFC", text)))


def _camel_parts(part: str) -> list[str]:
    """Split one ``_``-free part on case changes; digits stay with what precedes them."""
    pieces: list[str] = []
    start = 0
    for i in range(1, len(part)):
        previous, current = part[i - 1], part[i]
        following = part[i + 1] if i + 1 < len(part) else ""
        lower_to_upper = (previous.islower() or previous.isdigit()) and current.isupper()
        acronym_end = previous.isupper() and current.isupper() and following.islower()
        if lower_to_upper or acronym_end:
            pieces.append(part[start:i])
            start = i
    pieces.append(part[start:])
    return pieces


def subtokens(word: str) -> tuple[str, ...]:
    """The lowercase snake/camel subtokens of one word (``__init__`` -> ``init``)."""
    out: list[str] = []
    for part in word.split("_"):
        if part:
            out.extend(piece.lower() for piece in _camel_parts(part))
    return tuple(out)


def word_forms(word: str) -> tuple[str, ...]:
    """The distinct forms of one word occurrence: exact, lowercase, subtokens (in that order)."""
    forms: list[str] = []
    for form in (word, word.lower(), *subtokens(word)):
        if form not in forms:
            forms.append(form)
    return tuple(forms)


class CodeTokenizer:
    """The default :class:`TermTokenizer` (stateless)."""

    def document_terms(self, text: str) -> tuple[str, ...]:
        return tuple(form for word in words(text) for form in word_forms(word))

    def query_terms(self, text: str) -> tuple[str, ...]:
        return tuple(dict.fromkeys(self.document_terms(text)))

    def source_length(self, text: str) -> int:
        return len(words(text))


CODE_TOKENIZER: Final = CodeTokenizer()

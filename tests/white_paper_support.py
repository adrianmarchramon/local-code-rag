"""Helpers for tests/test_white_paper.py: the paper's PDF, its embedded source and its claims.

The PDF (docs/white_paper.pdf) is the only versioned form of the white paper. Its LaTeX source
travels inside it as an embedded file, which is extracted here with the standard library (re
and zlib). docs/white_paper_claims.json lists the paper's claims: each one quotes literal
fragments of one section of a repository file, or is a dated statement by the owner.

Only repository files are read. A claim may not cite data/, .env or eval/, except the verdict
line and the four-metric table of eval/ragas_report.md: that report is consumed line by line up
to line 18, and only lines 9 and 13-18 are kept. Logging follows src/logging_config.py: module
loggers, metadata only (counts and sizes).
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import zlib
from collections.abc import Collection, Iterable, Iterator, Sequence
from dataclasses import dataclass
from itertools import islice
from pathlib import Path, PurePosixPath
from typing import Final

LOGGER: Final = logging.getLogger(__name__)

ROOT: Final = Path(__file__).resolve().parents[1]
PDF_PATH: Final = ROOT / "docs" / "white_paper.pdf"
CLAIMS_PATH: Final = ROOT / "docs" / "white_paper_claims.json"
EMBEDDED_NAME: Final = "white_paper.tex"
DIARY: Final = "docs/decisions.md"
RAGAS_REPORT: Final = "eval/ragas_report.md"
REPORT_VERDICT_LINE: Final = 9
REPORT_TABLE_LINES: Final = range(13, 19)
#: The verdict line and the four-metric table: the only lines of the RAGAS report ever read.
READABLE_REPORT_LINES: Final = frozenset({REPORT_VERDICT_LINE, *REPORT_TABLE_LINES})

_FORBIDDEN_PREFIXES: Final = ("data/", "eval/", ".git/")
_FORBIDDEN_NAMES: Final = frozenset({".env"})
_FORBIDDEN_WORDS: Final = ("golden", "baseline", "reference", "review", "record")
_FILE_SECTION: Final = "(file)"
_LINE_SECTION: Final = re.compile(r"L(\d+)(?:-(\d+))?")
_DIARY_H2: Final = re.compile(r"^## (\d+)\.")
_DIARY_BOLD: Final = re.compile(r"^\*\*(\d+\.\d+)\b")
_HEADING: Final = re.compile(r"^#{1,6} +(.+?)\s*$")

_STARTXREF: Final = re.compile(rb"startxref\s+(\d+)\s+%%EOF\s*\Z")
_XREF_SUBSECTION: Final = re.compile(rb"\s*(\d+) (\d+)[ \t]*\r?\n")
_XREF_ENTRY_SIZE: Final = 20
_LENGTH: Final = re.compile(rb"/Length (\d+)\s*(?:/|>>)")
_ATTACHMENTS: Final = re.compile(rb"/EmbeddedFiles << /Names \[(.*?)\] >>", re.DOTALL)
_ATTACHMENT_NAME: Final = re.compile(rb"\((.*?)\) \d+ 0 R")
_EMBEDDED_REF: Final = re.compile(rb"/EF << /F (\d+) 0 R >>")
_FONT_NAME: Final = re.compile(rb"/(?:BaseFont|FontName) /([\w+-]+)")

_BEGIN_DOCUMENT: Final = "\\begin{document}"
_COMMENT: Final = re.compile(r"(?<!\\)%.*")
_TIKZ: Final = re.compile(r"\\begin\{tikzpicture\}.*?\\end\{tikzpicture\}", re.DOTALL)
_TABULAR_SPEC: Final = re.compile(r"\\begin\{(?:tabularx|tabular)\}(?:\{\\textwidth\})?\{[^}]*\}")
_CROSS_REFERENCE: Final = re.compile(r"\\(label|ref|pageref)\{([^}]*)\}")
_DIARY_REFERENCE: Final = re.compile(r"\\S(\d+(?:\.\d+)?)")
_CODE: Final = re.compile(r"\\code\{([^{}]*)\}")
_CITED_HEADINGS: Final = re.compile(r"\\code\{([^{}]+\.md)\},?\s+((?:``[^`']+''(?:\s+and\s+)?)+)")
_QUOTED: Final = re.compile(r"``([^`']+)''")
_QUOTE_BLOCK: Final = re.compile(r"\\begin\{quote\}(.*?)\\end\{quote\}", re.DOTALL)
_SOURCES: Final = re.compile(r"\\sources\{")

_FIGURE: Final = re.compile(r"(?<![\w.])(\d[\d,]*(?:\.\d+)*)([bBmMkK]?)(?!\w)")
_DATE: Final = re.compile(r"\d{4}-\d{2}-\d{2}")
_HEX: Final = re.compile(r"(?<!\w)[0-9a-f]{8,}(?!\w)")
_WHOLE_FLOAT: Final = re.compile(r"\d+\.0+")
_DIGIT_GROUP: Final = re.compile(r"(\d)_(\d)")


class WhitePaperError(Exception):
    """Base class for the white-paper checks."""


class PdfFormatError(WhitePaperError):
    """The PDF does not have the layout these checks rely on."""


class EmbeddedSourceError(WhitePaperError):
    """The PDF does not carry its LaTeX source as expected."""


class ClaimsFormatError(WhitePaperError):
    """The claims file does not have the expected shape."""


class ForbiddenSourceError(WhitePaperError):
    """A claim cites a file, or a part of one, that must not be read."""


class SectionNotFoundError(WhitePaperError):
    """A cited section or line does not exist in the cited file."""


def sha256_hex(data: bytes) -> str:
    """Hex sha256 of ``data``."""
    return hashlib.sha256(data).hexdigest()


def collapse(text: str) -> str:
    """Collapse every run of whitespace into one space."""
    return " ".join(text.split())


# --- The PDF --------------------------------------------------------------------------------


@dataclass(frozen=True)
class PdfFile:
    """A PDF with a classic cross-reference table: every dictionary is stored uncompressed."""

    data: bytes

    @classmethod
    def read(cls, path: Path = PDF_PATH) -> PdfFile:
        """Read the PDF at ``path``."""
        return cls(path.read_bytes())

    @property
    def sha256(self) -> str:
        """Hex sha256 of the whole file."""
        return sha256_hex(self.data)

    def offsets(self) -> dict[int, int]:
        """Map each in-use object number to its byte offset, from the cross-reference table.

        Raises :class:`PdfFormatError` when the file ends in a cross-reference stream, which
        means some dictionaries may sit compressed inside object streams.
        """
        found = _STARTXREF.search(self.data)
        if found is None:
            raise PdfFormatError("no startxref at the end of the file")
        position = int(found.group(1))
        if self.data[position : position + 4] != b"xref":
            raise PdfFormatError("no classic cross-reference table")
        position += 4
        offsets: dict[int, int] = {}
        while (header := _XREF_SUBSECTION.match(self.data, position)) is not None:
            first, count = int(header.group(1)), int(header.group(2))
            position = header.end()
            for index in range(count):
                entry = self.data[position : position + _XREF_ENTRY_SIZE]
                if entry[17:18] == b"n":
                    offsets[first + index] = int(entry[:10])
                position += _XREF_ENTRY_SIZE
        if not offsets:
            raise PdfFormatError("empty cross-reference table")
        return offsets

    def dictionary(self, offset: int) -> bytes:
        """The object at ``offset`` up to its ``stream`` keyword or ``endobj``."""
        end = self.data.find(b"endobj", offset)
        if end < 0:
            raise PdfFormatError(f"no endobj after offset {offset}")
        stream = self.data.find(b"stream", offset, end)
        return self.data[offset : stream if stream >= 0 else end]

    def dictionaries(self) -> Iterator[bytes]:
        """Every object's dictionary part, never its stream data."""
        for offset in self.offsets().values():
            yield self.dictionary(offset)

    def attachment_names(self) -> tuple[str, ...]:
        """The names listed in the document's ``/EmbeddedFiles`` name tree."""
        tree = _ATTACHMENTS.search(self.data)
        if tree is None:
            return ()
        return tuple(name.decode("latin-1") for name in _ATTACHMENT_NAME.findall(tree.group(1)))

    def attachment(self, name: str) -> bytes:
        """Return the decoded bytes of the embedded file called ``name``."""
        marker = b"/F (" + name.encode("ascii") + b")"
        spec = next(
            (d for d in self.dictionaries() if b"/Type /Filespec" in d and marker in d), None
        )
        if spec is None:
            raise EmbeddedSourceError(f"no file specification for {name}")
        reference = _EMBEDDED_REF.search(spec)
        if reference is None:
            raise EmbeddedSourceError(f"the file specification for {name} has no /EF entry")
        offset = self.offsets().get(int(reference.group(1)))
        if offset is None:
            raise EmbeddedSourceError(f"the embedded stream of {name} is not in the table")
        head = self.dictionary(offset)
        length = _LENGTH.search(head)
        if b"/Type /EmbeddedFile" not in head or length is None:
            raise EmbeddedSourceError(f"object {reference.group(1).decode()} is not a stream")
        start = offset + len(head) + len(b"stream")
        start += 2 if self.data[start : start + 2] == b"\r\n" else 1
        raw = self.data[start : start + int(length.group(1))]
        tail = self.data[start + len(raw) : start + len(raw) + 12].lstrip(b"\r\n")
        if not tail.startswith(b"endstream"):
            raise EmbeddedSourceError(f"the stream of {name} does not end at its /Length")
        try:
            content = zlib.decompress(raw) if b"/FlateDecode" in head else raw
        except zlib.error as error:
            raise EmbeddedSourceError(f"the stream of {name} does not inflate") from error
        LOGGER.debug("white_paper.attachment_read", extra={"bytes": len(content)})
        return content

    def unembedded_fonts(self) -> list[str]:
        """Names of fonts whose program is not embedded in the file."""
        missing: list[str] = []
        for entry in self.dictionaries():
            is_descriptor = b"/Type /FontDescriptor" in entry
            is_font = re.search(rb"/Type /Font\b(?!Descriptor)", entry) is not None
            lacks = (is_descriptor and b"/FontFile" not in entry) or (
                is_font and b"/FontDescriptor" not in entry
            )
            if lacks:
                name = _FONT_NAME.search(entry)
                missing.append(name.group(1).decode("latin-1") if name else "?")
        return missing


# --- The claims -----------------------------------------------------------------------------


@dataclass(frozen=True)
class FileSource:
    """Literal fragments, in order, of one section of a repository file."""

    file: str
    section: str
    line: int
    fragments: tuple[str, ...]


@dataclass(frozen=True)
class OwnerSource:
    """A dated statement by the owner, checked against the claims it names."""

    statement: str
    quoted_in_paper: bool
    adjusted: bool
    checked_against: tuple[str, ...]


@dataclass(frozen=True)
class Claim:
    """One claim of the paper and its source."""

    id: str
    paper_section: str
    kind: str
    as_of: str
    text: str
    source: FileSource | OwnerSource


@dataclass(frozen=True)
class ClaimsFile:
    """docs/white_paper_claims.json, parsed."""

    pdf_sha256: str
    source_sha256: str
    figure_exceptions: frozenset[str]
    claims: tuple[Claim, ...]

    @property
    def by_id(self) -> dict[str, Claim]:
        """Claims keyed by ID."""
        return {claim.id: claim for claim in self.claims}

    def file_claims(self) -> list[tuple[Claim, FileSource]]:
        """Claims quoted from repository files."""
        return [(c, c.source) for c in self.claims if isinstance(c.source, FileSource)]

    def owner_claims(self) -> list[tuple[Claim, OwnerSource]]:
        """Claims that are the owner's statements."""
        return [(c, c.source) for c in self.claims if isinstance(c.source, OwnerSource)]

    def corpus(self) -> str:
        """Every quoted fragment, plus the owner's statements and their dates."""
        parts: list[str] = []
        for claim in self.claims:
            if isinstance(claim.source, FileSource):
                parts.extend(claim.source.fragments)
            else:
                parts.extend((claim.text, claim.source.statement))
        return "\n".join(parts)


def _text(entry: dict[str, object], key: str) -> str:
    value = entry.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ClaimsFormatError(f"{key!r} must be a non-empty string in {entry.get('id')!r}")
    return value


def _texts(entry: dict[str, object], key: str, *, allow_empty: bool = False) -> tuple[str, ...]:
    value = entry.get(key)
    if not isinstance(value, list) or not all(isinstance(v, str) and v.strip() for v in value):
        raise ClaimsFormatError(f"{key!r} must be a list of strings in {entry.get('id')!r}")
    if not value and not allow_empty:
        raise ClaimsFormatError(f"{key!r} must not be empty in {entry.get('id')!r}")
    return tuple(str(v) for v in value)


def _mapping(value: object, where: str) -> dict[str, object]:
    if not isinstance(value, dict) or not all(isinstance(k, str) for k in value):
        raise ClaimsFormatError(f"{where} must be a JSON object")
    return {str(k): v for k, v in value.items()}


def _source(entry: dict[str, object]) -> FileSource | OwnerSource:
    source = _mapping(entry.get("source"), f"the source of {entry.get('id')!r}")
    if "file" in source:
        line = source.get("line")
        if not isinstance(line, int) or isinstance(line, bool) or line < 1:
            raise ClaimsFormatError(f"'line' must be a positive integer in {entry.get('id')!r}")
        return FileSource(
            file=_text(source, "file"),
            section=_text(source, "section"),
            line=line,
            fragments=_texts(source, "fragments"),
        )
    flags = {key: source.get(key) for key in ("quoted_in_paper", "adjusted")}
    if not all(isinstance(flag, bool) for flag in flags.values()):
        raise ClaimsFormatError(f"owner flags must be booleans in {entry.get('id')!r}")
    return OwnerSource(
        statement=_text(source, "statement"),
        quoted_in_paper=flags["quoted_in_paper"] is True,
        adjusted=flags["adjusted"] is True,
        checked_against=_texts(source, "checked_against", allow_empty=True),
    )


def load_claims(path: Path = CLAIMS_PATH) -> ClaimsFile:
    """Parse the claims file, raising :class:`ClaimsFormatError` on any unexpected shape."""
    document = _mapping(json.loads(path.read_text(encoding="utf-8")), "the claims file")
    paper = _mapping(document.get("paper"), "'paper'")
    entries = document.get("claims")
    if not isinstance(entries, list) or not entries:
        raise ClaimsFormatError("'claims' must be a non-empty list")
    claims: list[Claim] = []
    for raw in entries:
        entry = _mapping(raw, "each claim")
        claims.append(
            Claim(
                id=_text(entry, "id"),
                paper_section=_text(entry, "paper_section"),
                kind=_text(entry, "kind"),
                as_of=_text(entry, "as_of"),
                text=_text(entry, "claim"),
                source=_source(entry),
            )
        )
    ids = [claim.id for claim in claims]
    if len(set(ids)) != len(ids):
        raise ClaimsFormatError("claim IDs must be unique")
    exceptions = _texts(document, "figure_exceptions", allow_empty=True)
    LOGGER.debug("white_paper.claims_loaded", extra={"claims": len(claims)})
    return ClaimsFile(
        pdf_sha256=_text(paper, "pdf_sha256"),
        source_sha256=_text(paper, "source_sha256"),
        figure_exceptions=frozenset(exceptions),
        claims=tuple(claims),
    )


# --- The cited repository files -------------------------------------------------------------


def section_names(path: str, lines: Sequence[str]) -> list[str]:
    """Name the section of each line.

    In the diary: ``§header``, ``§N`` for ``## N.`` headings, ``§N.M`` for lines that start with
    ``**N.M`` and ``§Appendix``. In other Markdown files: ``#(top)``, then ``#Heading`` for each
    ``## Heading``. Any other file is one section, ``(file)``.
    """
    if not path.endswith(".md"):
        return [_FILE_SECTION] * len(lines)
    diary = path == DIARY
    current = "\u00a7header" if diary else "#(top)"
    names: list[str] = []
    for line in lines:
        if diary:
            if heading := _DIARY_H2.match(line):
                current = "\u00a7" + heading.group(1)
            elif line.startswith("## Appendix"):
                current = "\u00a7Appendix"
            if bold := _DIARY_BOLD.match(line):
                current = "\u00a7" + bold.group(1)
        elif line.startswith("## "):
            current = "#" + line[3:].strip()
        names.append(current)
    return names


def find_in_order(text: str, fragments: Sequence[str]) -> int | None:
    """Where the first fragment starts, if every fragment occurs in ``text`` in this order."""
    position, first = 0, None
    for fragment in fragments:
        needle = collapse(fragment)
        found = text.find(needle, position)
        if not needle or found < 0:
            return None
        first = found if first is None else first
        position = found + len(needle)
    return first


@dataclass(frozen=True)
class TextBlock:
    """Whitespace-collapsed lines joined by spaces, with each line's offset in the text."""

    text: str
    offsets: tuple[tuple[int, int], ...]

    @classmethod
    def of(cls, numbered_lines: Iterable[tuple[int, str]]) -> TextBlock:
        """Build a block from ``(line number, line)`` pairs; blank lines are skipped."""
        parts: list[str] = []
        offsets: list[tuple[int, int]] = []
        size = 0
        for number, line in numbered_lines:
            text = collapse(line)
            if text:
                start = size + (1 if parts else 0)
                offsets.append((start, number))
                parts.append(text)
                size = start + len(text)
        return cls(" ".join(parts), tuple(offsets))

    def line_at(self, position: int) -> int:
        """The line on which ``position`` falls."""
        line = self.offsets[0][1]
        for start, number in self.offsets:
            if start > position:
                break
            line = number
        return line

    def find(self, fragments: Sequence[str]) -> int | None:
        """The line where the fragments begin, if they occur in this order."""
        found = find_in_order(self.text, fragments)
        return None if found is None else self.line_at(found)


def line_span(section: str) -> tuple[int, int] | None:
    """``L9`` -> (9, 9), ``L15-18`` -> (15, 18); None for named sections."""
    match = _LINE_SECTION.fullmatch(section)
    if match is None:
        return None
    first = int(match.group(1))
    return first, int(match.group(2) or first)


class Repository:
    """Read-only access to the repository files that claims may cite."""

    def __init__(self, root: Path = ROOT) -> None:
        self._root = root
        self._sections: dict[str, dict[str, TextBlock]] = {}

    @staticmethod
    def check_citable(path: str, section: str) -> None:
        """Raise :class:`ForbiddenSourceError` unless ``path`` (and ``section``) may be read."""
        pure = PurePosixPath(path)
        if pure.is_absolute() or ".." in pure.parts:
            raise ForbiddenSourceError(f"{path}: not a path inside the repository")
        if path == RAGAS_REPORT:
            span = line_span(section)
            if span is None or not set(range(span[0], span[1] + 1)) <= READABLE_REPORT_LINES:
                raise ForbiddenSourceError(f"{path}: only lines 9 and 13-18 may be cited")
            return
        lowered = path.lower()
        if (
            pure.name in _FORBIDDEN_NAMES
            or lowered.startswith(_FORBIDDEN_PREFIXES)
            or any(word in lowered for word in _FORBIDDEN_WORDS)
        ):
            raise ForbiddenSourceError(f"{path}: may not be cited")

    def lines(self, path: str, numbers: Collection[int]) -> dict[int, str]:
        """Read ``numbers`` lines only; the file is read no further than the last of them."""
        wanted = set(numbers)
        with (self._root / path).open(encoding="utf-8") as handle:
            head = [line.rstrip("\n") for line in islice(handle, max(wanted))]
        if len(head) < max(wanted):
            raise SectionNotFoundError(f"{path} has fewer than {max(wanted)} lines")
        return {number: head[number - 1] for number in sorted(wanted)}

    def sections(self, path: str) -> dict[str, TextBlock]:
        """Every section of ``path`` (see :func:`section_names`) as a text block."""
        if path not in self._sections:
            lines = (self._root / path).read_text(encoding="utf-8").split("\n")
            grouped: dict[str, list[tuple[int, str]]] = {}
            for number, (line, name) in enumerate(
                zip(lines, section_names(path, lines), strict=True), start=1
            ):
                grouped.setdefault(name, []).append((number, line))
            self._sections[path] = {name: TextBlock.of(rows) for name, rows in grouped.items()}
        return self._sections[path]

    def headings(self, path: str) -> set[str]:
        """The text of every Markdown heading in ``path``, at any level."""
        lines = (self._root / path).read_text(encoding="utf-8").split("\n")
        return {match.group(1) for line in lines if (match := _HEADING.match(line))}

    def locate(self, source: FileSource) -> int | None:
        """The line where the source's fragments begin in its section, or None."""
        self.check_citable(source.file, source.section)
        span = line_span(source.section)
        if span is not None:
            numbers = range(span[0], span[1] + 1)
            found = self.lines(source.file, numbers)
            return TextBlock.of((number, found[number]) for number in numbers).find(
                source.fragments
            )
        block = self.sections(source.file).get(source.section)
        if block is None:
            raise SectionNotFoundError(f"{source.file} has no section {source.section}")
        return block.find(source.fragments)

    def exists(self, path: str) -> bool:
        """Whether ``path`` names a file or directory of the repository."""
        return (self._root / path).exists()


# --- The LaTeX source -----------------------------------------------------------------------


_PLAIN_REPLACEMENTS: Final = (
    ("``", '"'),
    ("''", '"'),
    ("---", "\u2014"),
    ("--", "\u2013"),
    ("\\%", "%"),
    ("\\&", "&"),
    ("\\_", "_"),
    ("\\#", "#"),
    ("\\geq", "\u2265"),
    ("\\leq", "\u2264"),
    ("\\Delta", "\u0394"),
    ("\\,", " "),
    ("\\\\", " "),
    ("~", " "),
    ("$", ""),
)
_PLAIN_COMMANDS: Final = re.compile(r"\\(?:textbf|emph|textit|code|texttt)\{([^{}]*)\}")
_PLAIN_DROP: Final = re.compile(r"\\setlength\{\\parskip\}\{[^}]*\}|\\small\b")


def latex_to_plain(text: str) -> str:
    """Plain text of a LaTeX fragment that uses only this paper's inline markup."""
    text = _PLAIN_DROP.sub("", text)
    previous = None
    while previous != text:
        previous, text = text, _PLAIN_COMMANDS.sub(r"\1", text)
    for old, new in _PLAIN_REPLACEMENTS:
        text = text.replace(old, new)
    return collapse(text)


def plain_quotes(text: str) -> str:
    """Typographic quotes as straight ones, whitespace collapsed (for comparisons)."""
    table = str.maketrans({"\u201c": '"', "\u201d": '"', "\u2018": "'", "\u2019": "'"})
    return collapse(text.translate(table))


def figure_tokens(text: str) -> set[str]:
    """Figures in ``text``: digits with thousands separators, decimals and a b/m/k suffix."""
    text = _DIGIT_GROUP.sub(r"\1\2", text)
    return {
        (match.group(1).rstrip(",").replace(",", "") + match.group(2)).lower()
        for match in _FIGURE.finditer(text)
    }


def corpus_tokens(text: str) -> set[str]:
    """Like :func:`figure_tokens`, plus ``N`` for every ``N.0`` (``1.000`` also counts as 1)."""
    tokens = figure_tokens(text)
    return tokens | {t.split(".")[0] for t in tokens if _WHOLE_FLOAT.fullmatch(t)}


def dates(text: str) -> set[str]:
    """ISO dates in ``text``."""
    return set(_DATE.findall(text))


def without_dates(text: str) -> str:
    """``text`` with its ISO dates blanked out, so their parts are not read as figures."""
    return _DATE.sub(" ", text)


def hex_digests(text: str) -> set[str]:
    """Lower-case hex strings of eight characters or more (hashes, digests, fingerprints)."""
    return set(_HEX.findall(text))


class LatexSource:
    """The paper's LaTeX source, split into preamble and body (comments removed)."""

    def __init__(self, text: str) -> None:
        preamble, marker, body = text.partition(_BEGIN_DOCUMENT)
        if not marker:
            raise EmbeddedSourceError("the source has no \\begin{document}")
        self.text = text
        self.preamble = preamble
        self.body = _COMMENT.sub("", body)

    @classmethod
    def from_pdf(cls, pdf: PdfFile) -> LatexSource:
        """The source embedded in ``pdf``."""
        return cls(pdf.attachment(EMBEDDED_NAME).decode("utf-8"))

    def figure_body(self) -> str:
        """The body without cross-references, TikZ options and coordinates, column specs and
        diary section numbers: what remains holds the figures, dates and digests it states."""
        body = _CROSS_REFERENCE.sub("", self.body)

        def strip_tikz(match: re.Match[str]) -> str:
            return re.sub(r"\([^)]*\)", "", re.sub(r"\[[^\]]*\]", "", match.group(0)))

        body = _TIKZ.sub(strip_tikz, body)
        body = _TABULAR_SPEC.sub("", body)
        return _DIARY_REFERENCE.sub("", body)

    def diary_sections(self) -> set[str]:
        """Diary sections cited as ``\\S N`` or ``\\S N.M``."""
        return {"\u00a7" + number for number in _DIARY_REFERENCE.findall(self.body)}

    def cross_references(self) -> tuple[set[str], set[str]]:
        """(labels defined, labels referenced)."""
        labels: set[str] = set()
        references: set[str] = set()
        for kind, name in _CROSS_REFERENCE.findall(self.body):
            (labels if kind == "label" else references).add(name)
        return labels, references

    def code_items(self) -> list[str]:
        """The arguments of every ``\\code{...}``, in order."""
        return _CODE.findall(self.body)

    def source_blocks(self) -> list[str]:
        """The arguments of every ``\\sources{...}`` (balanced braces)."""
        blocks: list[str] = []
        for start in _SOURCES.finditer(self.body):
            depth, position = 1, start.end()
            while depth and position < len(self.body):
                depth += {"{": 1, "}": -1}.get(self.body[position], 0)
                position += 1
            blocks.append(self.body[start.end() : position - 1])
        return blocks

    def cited_headings(self) -> list[tuple[str, str]]:
        """``(file, heading)`` for each ``\\code{file.md}, ``Heading''`` citation."""
        return [
            (match.group(1), heading)
            for match in _CITED_HEADINGS.finditer(self.body)
            for heading in _QUOTED.findall(match.group(2))
        ]

    def quote_paragraphs(self) -> list[list[str]]:
        """The plain-text paragraphs of each ``quote`` environment, in order."""
        return [
            [latex_to_plain(p) for p in re.split(r"\n\s*\n", block) if latex_to_plain(p)]
            for block in _QUOTE_BLOCK.findall(self.body)
        ]

    def table_rows(self, label: str) -> list[list[str]]:
        """The plain-text cells of each body row of the table labelled ``label``."""
        end = self.body.find("\\label{" + label + "}")
        start = self.body.rfind("\\begin{table}", 0, end)
        if end < 0 or start < 0:
            raise SectionNotFoundError(f"no table labelled {label}")
        table = self.body[start:end]
        rows = table.split("\\midrule", 1)[-1].split("\\bottomrule", 1)[0]
        return [
            [latex_to_plain(cell) for cell in row.split("&")]
            for row in rows.split("\\\\")
            if row.strip()
        ]

"""Guard for the white paper, docs/white_paper.pdf (offline, deterministic, standard library).

The PDF is the only versioned form of the paper and carries its LaTeX source as an embedded
file; docs/white_paper_claims.json lists the paper's claims with their sources. The tests check
that:

- the PDF and its embedded source (extracted with zlib) have the sha256 the claims file records;
- every claim's fragments still occur, in order, in the cited section of the cited file, and no
  claim cites data/, .env or eval/, except the RAGAS report's verdict line and metric table;
- every figure, date and digest of the paper occurs in a quoted fragment or an owner statement
  (or is a listed exception); each owner statement's figures occur in the claims it cites, and
  the statements the paper quotes are in it word for word, as is the README passage it quotes;
- the RAGAS table and verdict match the report's four-metric table and verdict line;
- every cross-reference, cited diary section, cited heading and cited path exists;
- the paper holds no user paths, remote resources, external actions or unembedded fonts, and
  none of the absolute claims of ABSOLUTE_CLAIMS.
"""

import json
import re
import zlib
from pathlib import Path
from typing import Final

import pytest
from white_paper_support import (
    DIARY,
    EMBEDDED_NAME,
    RAGAS_REPORT,
    REPORT_TABLE_LINES,
    REPORT_VERDICT_LINE,
    Claim,
    ClaimsFormatError,
    EmbeddedSourceError,
    FileSource,
    ForbiddenSourceError,
    LatexSource,
    PdfFile,
    PdfFormatError,
    Repository,
    corpus_tokens,
    dates,
    figure_tokens,
    find_in_order,
    hex_digests,
    latex_to_plain,
    load_claims,
    plain_quotes,
    sha256_hex,
    without_dates,
)

CLAIMS: Final = load_claims()
FILE_CLAIMS: Final = CLAIMS.file_claims()
QUOTED_STATEMENTS: Final = [c for c, s in CLAIMS.owner_claims() if s.quoted_in_paper]

#: Absolute claims the paper must not make (the project's evidence is scoped, never total).
ABSOLUTE_CLAIMS: Final = re.compile(
    r"\b(?:no|zero|without)\s+hallucinations?\b"
    r"|\bhallucination[- ]free\b"
    r"|\bnever\s+hallucinates?\b"
    r"|\bnothing\s+(?:ever\s+)?leaves\b"
    r"|\bno\s+data\s+(?:ever\s+)?leaves\b"
    r"|\bzero\s+(?:data\s+)?leaks?\b"
    r"|\bleak[- ]proof\b"
    r"|(?:\b100\s*%|\bfully|\bcompletely|\bperfectly|\btotally)\s+"
    r"(?:private|secure|safe|accurate|correct|reliable)\b"
    r"|\bguaranteed?\s+(?:privacy|correctness|accuracy|security)\b"
    r"|\bguarantees\b"
    r"|\balways\s+(?:correct|right|accurate|grounded)\b"
    r"|\bevery\s+(?:answer|claim)\s+(?:carries|has|cites)\b"
    r"|\bgrounded\s+or\s+silent\b"
    r"|\bbullet-?proof\b|\bairtight\b|\bunhackable\b",
    re.IGNORECASE,
)
USER_PATH: Final = re.compile(
    r"/home/[^/\s]+|/Users/[^/\s]+|/root/|/tmp/|[A-Za-z]:\\Users\\", re.IGNORECASE
)
REMOTE_IN_SOURCE: Final = re.compile(
    r"\\(?:url|href|includegraphics|include|write18|directlua|ShellEscape)\b"
    r"|https?://|ftp://|www\.",
    re.IGNORECASE,
)
LOCAL_INPUTS: Final = frozenset({"glyphtounicode"})
EXTERNAL_ACTIONS: Final = re.compile(
    rb"/(?:URI|Launch|JavaScript|JS|SubmitForm|ImportData|GoToR|GoToE|RichMedia|Sound|Movie)"
    rb"(?![A-Za-z])"
)
REPO_PATH: Final = re.compile(r"[\w.-]+(?:/[\w.-]+)*/?")
FILE_NAME: Final = re.compile(r"[\w.-]+\.(?:py|md|toml|yaml|yml|json|sh|pdf)|Makefile|Dockerfile")
REPORT_VALUE: Final = re.compile(r"(\d+\.\d+) \((\d+)/(\d+)\)")
REPORT_VERDICT: Final = re.compile(r"Verdict `([a-z_]+)` by the protocol `([0-9a-f]+)`")


@pytest.fixture(scope="module")
def pdf() -> PdfFile:
    """The versioned PDF."""
    return PdfFile.read()


@pytest.fixture(scope="module")
def paper(pdf: PdfFile) -> LatexSource:
    """The LaTeX source embedded in the PDF."""
    return LatexSource.from_pdf(pdf)


@pytest.fixture(scope="module")
def repository() -> Repository:
    """Read-only access to the cited repository files."""
    return Repository()


# --- The artefact ---------------------------------------------------------------------------


def test_the_pdf_has_the_recorded_sha256(pdf: PdfFile) -> None:
    assert pdf.sha256 == CLAIMS.pdf_sha256


def test_the_embedded_source_is_the_only_attachment_and_has_the_recorded_sha256(
    pdf: PdfFile,
) -> None:
    assert pdf.attachment_names() == (EMBEDDED_NAME,)
    assert sha256_hex(pdf.attachment(EMBEDDED_NAME)) == CLAIMS.source_sha256


# --- Claims and sources ---------------------------------------------------------------------


def test_claims_cite_only_readable_files() -> None:
    refused: list[str] = []
    for claim, source in FILE_CLAIMS:
        try:
            Repository.check_citable(source.file, source.section)
        except ForbiddenSourceError as error:
            refused.append(f"{claim.id}: {error}")
    assert refused == []


@pytest.mark.parametrize(("claim", "source"), FILE_CLAIMS, ids=[c.id for c, _ in FILE_CLAIMS])
def test_quoted_fragments_are_still_in_their_section(
    claim: Claim, source: FileSource, repository: Repository
) -> None:
    found = repository.locate(source)
    assert found is not None, f"{claim.id}: not found in {source.file} {source.section}"


def test_owner_statements_cite_existing_claims() -> None:
    known = set(CLAIMS.by_id)
    unknown = [
        (claim.id, cited)
        for claim, source in CLAIMS.owner_claims()
        for cited in source.checked_against
        if cited not in known
    ]
    assert unknown == []


def test_figures_in_owner_statements_occur_in_the_claims_they_cite() -> None:
    by_id = CLAIMS.by_id
    uncited: dict[str, list[str]] = {}
    for claim, source in CLAIMS.owner_claims():
        cited = [by_id[ref].source for ref in source.checked_against]
        text = "\n".join(f for s in cited if isinstance(s, FileSource) for f in s.fragments)
        missing = figure_tokens(without_dates(claim.text)) - corpus_tokens(text)
        if missing:
            uncited[claim.id] = sorted(missing)
    assert uncited == {}


@pytest.mark.parametrize("claim", QUOTED_STATEMENTS, ids=[c.id for c in QUOTED_STATEMENTS])
def test_quoted_owner_statements_are_in_the_paper_word_for_word(
    claim: Claim, paper: LatexSource
) -> None:
    paragraphs = {plain_quotes(p) for block in paper.quote_paragraphs() for p in block}
    assert plain_quotes(claim.text) in paragraphs


def test_the_quoted_readme_passage_is_verbatim(paper: LatexSource, repository: Repository) -> None:
    heading = "What I learned"
    section = repository.sections("README.md")["#" + heading].text
    passage = section.removeprefix("## " + heading).removesuffix("---").strip()
    paragraphs = {plain_quotes(p) for block in paper.quote_paragraphs() for p in block}
    assert f"README's ``{heading}'', verbatim" in paper.body
    assert plain_quotes(passage) in paragraphs


# --- Figures --------------------------------------------------------------------------------


def test_every_figure_date_and_digest_comes_from_a_claim(paper: LatexSource) -> None:
    corpus = CLAIMS.corpus()
    body = paper.figure_body()
    known = corpus_tokens(corpus) | CLAIMS.figure_exceptions
    missing_figures = sorted(figure_tokens(without_dates(body)) - known)
    missing_dates = sorted(d for d in dates(body) if d not in corpus)
    missing_digests = sorted(h for h in hex_digests(body) if h not in corpus)
    assert (missing_figures, missing_dates, missing_digests) == ([], [], [])


def test_figure_exceptions_are_still_needed(paper: LatexSource) -> None:
    in_paper = figure_tokens(without_dates(paper.figure_body()))
    quoted = corpus_tokens(CLAIMS.corpus())
    stale = sorted(e for e in CLAIMS.figure_exceptions if e not in in_paper or e in quoted)
    assert stale == []


# --- The RAGAS report -----------------------------------------------------------------------


def test_the_ragas_table_matches_the_reports_metric_table(
    paper: LatexSource, repository: Repository
) -> None:
    lines = repository.lines(RAGAS_REPORT, REPORT_TABLE_LINES)
    header, _rule, *rows = [
        [cell.strip() for cell in line.strip().strip("|").split("|")] for line in lines.values()
    ]
    baseline, variant = header.index("Baseline (valid/n)"), header.index("Variant (valid/n)")
    report: dict[str, tuple[str, str, str]] = {}
    counts: set[tuple[str, ...]] = set()
    causes: set[str] = set()
    for row in rows:
        base, var = REPORT_VALUE.fullmatch(row[baseline]), REPORT_VALUE.fullmatch(row[variant])
        assert base is not None
        assert var is not None
        report[row[0]] = (row[1], base.group(1), var.group(1))
        counts |= {base.group(2, 3), var.group(2, 3)}
        causes |= {row[baseline + 1], row[variant + 1]}
    table = {cells[0]: (cells[1], cells[2], cells[3]) for cells in paper.table_rows("tab:ragas")}
    assert table == report
    assert len(counts) == 1
    assert causes == {"none"}
    [(valid, total)] = counts
    assert f"{valid} of {total} valid samples in every cell, no NaN" in paper.body


def test_the_ragas_verdict_matches_the_reports_verdict_line(
    paper: LatexSource, repository: Repository
) -> None:
    line = repository.lines(RAGAS_REPORT, [REPORT_VERDICT_LINE])[REPORT_VERDICT_LINE]
    found = REPORT_VERDICT.search(line)
    assert found is not None
    verdict, protocol = found.groups()
    assert f"The report's verdict is \\code{{{verdict}}}" in paper.body
    assert f"\\code{{{protocol}}}" in paper.body


# --- References, headings and paths ---------------------------------------------------------


def test_every_cross_reference_has_a_label(paper: LatexSource) -> None:
    labels, references = paper.cross_references()
    assert references
    assert references - labels == set()


def test_every_cited_diary_section_exists(paper: LatexSource, repository: Repository) -> None:
    cited = paper.diary_sections()
    assert cited
    assert cited - set(repository.sections(DIARY)) == set()


def test_every_cited_heading_exists(paper: LatexSource, repository: Repository) -> None:
    cited = paper.cited_headings()
    assert cited
    missing = [
        (file, heading) for file, heading in cited if heading not in repository.headings(file)
    ]
    assert missing == []


def test_every_cited_repository_path_exists(paper: LatexSource, repository: Repository) -> None:
    """A bare file name resolves against the folder of the last path cited before it."""
    checked, folder = 0, ""
    missing: list[str] = []
    for item in paper.code_items():
        if "/" in item and not item.startswith("/") and REPO_PATH.fullmatch(item):
            checked += 1
            if not repository.exists(item):
                missing.append(item)
            folder = item if item.endswith("/") else item.rpartition("/")[0] + "/"
        elif FILE_NAME.fullmatch(item):
            checked += 1
            if not (repository.exists(item) or repository.exists(folder + item)):
                missing.append(item)
    assert checked
    assert missing == []


# --- Privacy and wording --------------------------------------------------------------------


def test_the_paper_holds_no_user_paths(pdf: PdfFile, paper: LatexSource) -> None:
    assert USER_PATH.findall(paper.text) == []
    assert USER_PATH.findall(pdf.data.decode("latin-1")) == []


def test_the_paper_loads_and_links_nothing_remote(pdf: PdfFile, paper: LatexSource) -> None:
    assert REMOTE_IN_SOURCE.findall(paper.text) == []
    assert set(re.findall(r"\\input\{([^}]*)\}", paper.text)) <= LOCAL_INPUTS
    actions = [m.group(0) for d in pdf.dictionaries() for m in EXTERNAL_ACTIONS.finditer(d)]
    assert actions == []
    assert pdf.unembedded_fonts() == []


def test_the_paper_makes_no_absolute_claims(paper: LatexSource) -> None:
    assert ABSOLUTE_CLAIMS.findall(latex_to_plain(paper.body)) == []


# --- The checks themselves can fail ---------------------------------------------------------


def _pdf_with(objects: list[bytes]) -> bytes:
    """A minimal PDF with a classic cross-reference table holding ``objects`` (1, 2, ...)."""
    out, offsets = bytearray(b"%PDF-1.7\n"), []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n%b\nendobj\n" % (number, body)
    table = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    out += b"trailer\n<< /Size %d >>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, table)
    return bytes(out)


def _attachment_pdf(payload: bytes, *, length: int | None = None) -> PdfFile:
    stream = zlib.compress(payload)
    size = len(stream) if length is None else length
    return PdfFile(
        _pdf_with(
            [
                b"<< /Type /Filespec /F (white_paper.tex) /EF << /F 2 0 R >> >>",
                b"<< /Type /EmbeddedFile /Length %d /Filter /FlateDecode >>\nstream\n%b\nendstream"
                % (size, stream),
            ]
        )
    )


def test_an_embedded_file_is_inflated_from_its_stream() -> None:
    pdf = _attachment_pdf(b"\\begin{document}x")
    assert pdf.attachment(EMBEDDED_NAME) == b"\\begin{document}x"


def test_a_stream_that_does_not_end_at_its_length_is_refused() -> None:
    pdf = _attachment_pdf(b"\\begin{document}x", length=3)
    with pytest.raises(EmbeddedSourceError, match="does not end at its /Length"):
        pdf.attachment(EMBEDDED_NAME)


def test_a_pdf_without_the_attachment_is_refused() -> None:
    pdf = PdfFile(_pdf_with([b"<< /Type /Catalog >>"]))
    with pytest.raises(EmbeddedSourceError, match="no file specification"):
        pdf.attachment(EMBEDDED_NAME)


def test_a_pdf_without_a_classic_cross_reference_table_is_refused() -> None:
    with pytest.raises(PdfFormatError, match="no startxref"):
        PdfFile(b"%PDF-1.7\n").offsets()


def test_fragments_count_only_in_their_order() -> None:
    assert find_in_order("alpha beta gamma", ["alpha", "gamma"]) == 0
    assert find_in_order("alpha beta gamma", ["gamma", "alpha"]) is None
    assert find_in_order("alpha beta", ["alpha  beta"]) == 0


def test_figures_are_read_with_their_separators_and_suffixes() -> None:
    found = figure_tokens("4,683,087,561 bytes, 1.04 GB, 137M parameters and 0.000")
    assert found == {"4683087561", "1.04", "137m", "0.000"}
    assert {"1.000", "1"} <= corpus_tokens("1.000")


def test_absolute_claims_are_recognised_and_scoped_ones_are_not() -> None:
    for absolute in ("It has no hallucinations.", "Nothing leaves the host.", "100% private"):
        assert ABSOLUTE_CLAIMS.search(absolute), absolute
    for scoped in (
        "does not, by itself, guarantee that no traffic leaves the machine",
        'That "100% local" is not just pointing at localhost.',
        "at run time, no repository data, prompt or embedding leaves the host",
    ):
        assert ABSOLUTE_CLAIMS.search(scoped) is None, scoped


@pytest.mark.parametrize(
    ("path", "section"),
    [
        ("eval/ragas_report.md", "L22"),
        ("eval/ragas_report.md", "#(top)"),
        ("eval/retrieval_baseline.json", "(file)"),
        (".env", "(file)"),
        ("data/vector_store/x", "(file)"),
        ("../outside.md", "#(top)"),
        ("/etc/hostname", "(file)"),
    ],
)
def test_unreadable_sources_cannot_be_cited(path: str, section: str) -> None:
    with pytest.raises(ForbiddenSourceError):
        Repository.check_citable(path, section)


def test_the_readable_parts_of_the_ragas_report_can_be_cited() -> None:
    Repository.check_citable(RAGAS_REPORT, f"L{REPORT_VERDICT_LINE}")
    Repository.check_citable(RAGAS_REPORT, "L15-18")


def test_a_claim_without_a_source_is_refused(tmp_path: Path) -> None:
    broken = {
        "paper": {"pdf_sha256": "0" * 64, "source_sha256": "0" * 64},
        "figure_exceptions": [],
        "claims": [{"id": "X-1", "paper_section": "1", "kind": "code", "as_of": "-", "claim": "x"}],
    }
    path = tmp_path / "claims.json"
    path.write_text(json.dumps(broken), encoding="utf-8")
    with pytest.raises(ClaimsFormatError, match="source"):
        load_claims(path)


def test_plain_text_drops_this_papers_markup() -> None:
    text = r"\textbf{A ``b''} 5\% --- \code{x_y}, $\geq$ 2~3"
    assert latex_to_plain(text) == 'A "b" 5% \u2014 x_y, \u2265 2 3'

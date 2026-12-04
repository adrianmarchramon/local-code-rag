"""Phase 6, B6.4: do the frozen layers' lines match what an editor shows? (read-only checks)

The loader and the chunker are frozen (Phases 1-2); this only reads what they produce from
awkward files. The editor model here is the common one (vim, VS Code, ``git diff``): a line
ends at ``\\n``, ``\\r\\n`` or a lone ``\\r``; a BOM is not text. Phase 1's D5 normalizes the
same way, so line numbers match. Characters that ``str.splitlines`` also treats as line
breaks (form feed ``\\x0c``, ``U+2028``) do NOT start a line in the metadata (decision D5:
``\\n`` only): an editor that breaks lines on them would number later lines differently.
That is recorded as a known limit (docs section 20), not changed here.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from llama_index.core.schema import TextNode

from src.ingestion.chunker import chunk_documents
from src.ingestion.loader import load_repository


def _editor_lines(raw: bytes) -> list[str]:
    """Lines as a common editor shows them: \\n, \\r\\n and lone \\r end a line; BOM dropped."""
    text = raw.decode("utf-8-sig")
    return text.replace("\r\n", "\n").replace("\r", "\n").split("\n")


def _nodes(tmp_path: Path, files: dict[str, bytes]) -> dict[str, list[tuple[int, int, str]]]:
    root = tmp_path / "repo"
    for name, raw in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(raw)
    rules = tmp_path / "rules"
    rules.write_text("", encoding="utf-8")
    found: dict[str, list[tuple[int, int, str]]] = {}
    for node in chunk_documents(load_repository(root, rules_file=rules)):
        assert isinstance(node, TextNode)
        meta = node.metadata
        found.setdefault(str(meta["file_path"]), []).append(
            (int(meta["start_line"]), int(meta["end_line"]), node.text)
        )
    return found


def _check_against_editor(raw: bytes, spans: list[tuple[int, int, str]]) -> None:
    lines = _editor_lines(raw)
    for start, end, text in spans:
        assert 1 <= start <= end <= len(lines)
        window = "\n".join(lines[start - 1 : end])
        assert text in window  # the snippet is on exactly the lines the editor shows
        assert text.splitlines()[0].strip() in lines[start - 1]
        assert text.rstrip().splitlines()[-1].strip() in lines[end - 1]


BODY = "def alpha(value):\n    return value + 1\n\n\ndef beta(value):\n    return value * 2\n"


@pytest.mark.parametrize(
    ("name", "raw"),
    [
        ("crlf.py", BODY.replace("\n", "\r\n").encode()),
        ("lone_cr.py", BODY.replace("\n", "\r").encode()),
        ("bom.py", b"\xef\xbb\xbf" + BODY.encode()),
        ("no_final_newline.py", BODY.rstrip("\n").encode()),
        ("tabs.py", BODY.replace("    ", "\t").encode()),
        ("ñandú_módulo.py", BODY.encode()),
    ],
)
def test_line_numbers_match_a_common_editor(tmp_path: Path, name: str, raw: bytes) -> None:
    found = _nodes(tmp_path, {name: raw})

    (path,) = found
    assert path == name  # repository-relative, as written (no normalization of the name)
    _check_against_editor(raw, found[path])
    assert [start for start, _, _ in found[path]] == [1, 5]  # alpha on line 1, beta on line 5


def test_a_bom_never_reaches_the_snippet_text(tmp_path: Path) -> None:
    found = _nodes(tmp_path, {"bom.py": b"\xef\xbb\xbf" + BODY.encode()})
    assert not any("﻿" in text for _, _, text in found["bom.py"])


def test_one_very_long_line_is_cut_into_pieces_on_line_one(tmp_path: Path) -> None:
    raw = ("x = [" + ", ".join(f"'item{i:05d}'" for i in range(600)) + "]\n").encode()
    found = _nodes(tmp_path, {"long.py": raw})

    spans = found["long.py"]
    assert len(spans) > 1  # forced pieces (Phase 2 cap)
    assert all((start, end) == (1, 1) for start, end, _ in spans)
    assert all(text in raw.decode() for _, _, text in spans)  # literal pieces of the one line


def test_an_empty_file_yields_no_snippet(tmp_path: Path) -> None:
    found = _nodes(tmp_path, {"empty.py": b"", "other.py": BODY.encode()})
    assert "empty.py" not in found


@pytest.mark.parametrize("separator", ["\x0c", "\u2028"])
def test_form_feed_and_line_separator_do_not_start_a_line(tmp_path: Path, separator: str) -> None:
    """The known limit: these count as line breaks for str.splitlines, not for D5."""
    text = (
        f"def alpha(value):\n    return value{separator}+ 1\n\n\ndef beta(value):\n    return 2\n"
    )
    found = _nodes(tmp_path, {"odd.py": text.encode()})

    starts = [start for start, _, _ in found["odd.py"]]
    assert starts == [1, 5]  # \n-only numbering, as a common editor shows it
    assert len(text.splitlines()) == 7  # one more "line" for splitlines-based tools

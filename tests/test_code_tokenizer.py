"""Phase 4, Step 2: the code-aware tokenizer (pure; synthetic strings only)."""

from __future__ import annotations

import unicodedata

import pytest

from src.retrieval.code_tokenizer import CODE_TOKENIZER, subtokens, word_forms, words


@pytest.mark.parametrize(
    ("text", "terms"),
    [
        ("validate_token", ("validate_token", "validate", "token")),
        ("getUserID", ("getUserID", "getuserid", "get", "user", "id")),
        ("HTTPServer", ("HTTPServer", "httpserver", "http", "server")),
        ("__init__", ("__init__", "init")),
        ("MAX_RETRIES", ("MAX_RETRIES", "max_retries", "max", "retries")),
        ("src/auth.py", ("src", "auth", "py")),
        (
            "Configuración_Rápida",
            ("Configuración_Rápida", "configuración_rápida", "configuración", "rápida"),
        ),
        ("token", ("token",)),
        ("Token", ("Token", "token")),
        ("sha256 utf8 SHA256", ("sha256", "utf8", "SHA256", "sha256")),
        ("sha256Hash", ("sha256Hash", "sha256hash", "sha256", "hash")),
        ("IOError", ("IOError", "ioerror", "io", "error")),
        ("ÁrbolNodo", ("ÁrbolNodo", "árbolnodo", "árbol", "nodo")),
        ("a-b.c d", ("a", "b", "c", "d")),
    ],
)
def test_document_terms_table(text: str, terms: tuple[str, ...]) -> None:
    assert CODE_TOKENIZER.document_terms(text) == terms


def test_letters_and_digits_are_never_split() -> None:
    assert subtokens("utf8") == ("utf8",)
    assert subtokens("base64Encode") == ("base64", "encode")
    assert subtokens("HTTP2Server") == ("http2", "server")


def test_forms_are_distinct_per_occurrence_and_repeats_count_as_frequency() -> None:
    assert word_forms("max") == ("max",)
    assert CODE_TOKENIZER.document_terms("max max") == ("max", "max")


def test_query_terms_count_each_form_once_in_first_appearance_order() -> None:
    assert CODE_TOKENIZER.query_terms("token validate_token token") == (
        "token",
        "validate_token",
        "validate",
    )


def test_text_is_nfc_normalized_so_decomposed_accents_match() -> None:
    composed = "configuración"
    decomposed = unicodedata.normalize("NFD", composed)
    assert decomposed != composed

    assert CODE_TOKENIZER.document_terms(decomposed) == (composed,)
    assert words(decomposed) == (composed,)


def test_the_length_counts_source_words_not_forms() -> None:
    assert CODE_TOKENIZER.source_length("MAX_RETRIES = getUserID(src/auth.py)") == 5
    assert len(CODE_TOKENIZER.document_terms("MAX_RETRIES = getUserID(src/auth.py)")) == 12


def test_no_stemming_and_no_stopwords() -> None:
    assert CODE_TOKENIZER.document_terms("the tokens are running") == (
        "the",
        "tokens",
        "are",
        "running",
    )

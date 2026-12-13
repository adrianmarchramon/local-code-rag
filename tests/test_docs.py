"""Consistency guard for docs/decisions.md (no network, no Ollama).

Structure: the exact H2 headings exist. Anti-drift: the document names the default
models and context window taken from src/config.py, the single source of truth; the
DEFAULT_* constants do not depend on environment variables. Hygiene: no absolute user
paths. `TODO(user)` markers are allowed. Phase 1: every discard reason, every language label,
the frozen corpus commit and the expected totals are named. Phase 2: the installed tree-sitter
versions, every span kind and the chunk cap are named; Steps 3-6: every strategy, every
fallback reason and the node-ID namespace are named; Step 7: the chunk manifest's path, corpus
digest and totals are named, read from the manifest itself. Phase 3: the embedding recipe
(prefixes, verified digests, fingerprint) and the pinned Chroma versions are named; Steps
5-7: the load/search exit codes, the golden file and the key-test target are named.
"""

import json
import re
from importlib.metadata import version
from pathlib import Path

import pytest
from chunk_manifest import MANIFEST_PATH as CHUNK_MANIFEST_PATH
from corpus_manifest import FROZEN_CORPUS_SHA

from src import config
from src.ingestion.chunker import DEFAULT_MAX_CHUNK_CHARS
from src.ingestion.nodes import NODE_ID_NAMESPACE
from src.ingestion.reasons import DiscardReason
from src.ingestion.rules import IngestionRules
from src.ingestion.spans import SpanKind
from src.ingestion.strategies import FallbackReason, Strategy

DOC = Path(__file__).resolve().parents[1] / "docs" / "decisions.md"
REQUIRED_H2 = (
    "## 1. Use case",
    "## 2. Model choice and rationale",
    "## 3. The privacy argument",
    "## 4. Corpus selection",
    "## 5. Stack decisions",
    "## 6. Known gaps and open questions",
    "## 7. Phase 1 — Ingestion filtering (Steps 1\u20133)",  # \u2013: en dash (RUF001)
    "## 8. Phase 1 — Loading and metadata (Steps 4\u20135)",  # \u2013: en dash (RUF001)
    "## 9. Phase 1 — Languages, tests and closure (Steps 6\u20137)",  # \u2013: en dash
    "## 10. Phase 2 — Syntax-aware chunking (Steps 1\u20132)",  # \u2013: en dash
    "## 11. Phase 2 — Metadata, fallbacks and the chunker (Steps 3\u20136)",  # \u2013: en dash
    "## 12. Phase 2 — Step 7 and closure",
    "## 13. Phase 3 — Embeddings and indexing (Steps 1\u20134)",  # \u2013: en dash
    "## 14. Phase 3 — Steps 5\u20137 and closure",  # \u2013: en dash
    "## 15. Phase 4 — Retrieval (Steps 1\u20134)",  # \u2013: en dash
    "## 16. Phase 4 — Retrieval (Steps 5\u20137 and closure)",  # \u2013: en dash
    "## 17. Phase 5 — Grounded local generation (Steps 1\u20135)",  # \u2013: en dash
    "## 18. Phase 5 — Pipeline, CLI and the key test (Steps 6\u20138)",  # \u2013: en dash
    "## 19. Phase 5 — New candidates and the code-mode amendment",
    "## 20. Phase 6 — API and UI",
    "## 21. Phase 7 — RAGAS evaluation",
    "## 22. Phase 8 — Packaging and presentation",
)
USER_PATH = re.compile(r"/home/[^/\s]+|/Users/[^/\s]+|[A-Za-z]:\\Users\\", re.IGNORECASE)


def _doc_lines() -> list[str]:
    return DOC.read_text(encoding="utf-8").splitlines()


@pytest.mark.parametrize("heading", REQUIRED_H2)
def test_required_h2_heading_is_present(heading: str) -> None:
    assert heading in _doc_lines()


@pytest.mark.parametrize(
    "default",
    [
        config.DEFAULT_CODE_MODEL,
        config.CODE_BASE_MODEL,
        config.DEFAULT_EMBEDDING_MODEL,
        str(config.DEFAULT_LLM_CONTEXT_WINDOW),
    ],
)
def test_document_names_the_configured_defaults(default: str) -> None:
    assert default in "\n".join(_doc_lines()), f"docs/decisions.md does not mention {default!r}"


def test_document_contains_no_absolute_user_paths() -> None:
    assert [m for line in _doc_lines() for m in USER_PATH.findall(line)] == []


def test_document_records_the_measured_ollama_install_date() -> None:
    """Sections 3.3 and 6 asked for it (`TODO(user)`); `stat` and the owner answered on 2026-12-13.

    The birth times date the current installation or update only: the first one was not recorded.
    """
    lines = _doc_lines()
    installation = [ln for ln in lines if ln.startswith("| Ollama installation (official script)")]
    install_date = [ln for ln in lines if ln.startswith("| Ollama install date |")]
    assert len(installation) == 1, "section 3.3: one installation row"
    assert len(install_date) == 1, "section 6: one install-date row"
    for line in installation + install_date:
        assert "TODO(user)" not in line
        assert "2026-09-13" in line
        assert "current installation or update (0.34.0)" in line
    assert "the first one was not recorded" in installation[0]
    assert "the first installation was not recorded" in install_date[0]


def test_document_records_the_owners_answers_to_sections_2_and_16() -> None:
    """The owner answered the last open questions on 2026-12-13, in their own words where asked."""
    lines = _doc_lines()
    why = [ln for ln in lines if ln.startswith("Why 16384, and not 8192 or 32768?")]
    wait = [ln for ln in lines if ln.startswith("Is a 4\u20135 minute answer acceptable")]
    review = [ln for ln in lines if ln.startswith("**16.9 Owner's review (Gate 3)**")]
    assert len(why) == len(wait) == len(review) == 1
    assert "The owner's answer [U], 2026-12-13" in why[0]
    assert "our measured ~4,900-token test prompt" in why[0]  # one needle prompt, not every prompt
    assert "The owner's answer [U], 2026-12-13" in wait[0]
    assert "reducing prompt size" in wait[0]
    assert "The 1\u20133 minutes are measured in 22.1." in wait[0]
    assert "the owner deferred it on purpose (2026-12-13) [U]" in review[0]
    assert "Phase 7 evaluated only the `top_n` variant (F7-P1)" in review[0]
    for line in why + wait + review:
        assert "TODO(user)" not in line


@pytest.mark.parametrize("reason", [reason.value for reason in DiscardReason])
def test_document_names_every_discard_reason(reason: str) -> None:
    assert f"`{reason}`" in "\n".join(_doc_lines()), (
        f"docs/decisions.md does not explain {reason!r}"
    )


@pytest.mark.parametrize("label", sorted(IngestionRules().languages))
def test_document_names_every_language_label(label: str) -> None:
    assert f"`{label}`" in "\n".join(_doc_lines()), f"docs/decisions.md does not list {label!r}"


def test_document_names_the_frozen_corpus_and_the_expected_totals() -> None:
    text = "\n".join(_doc_lines())

    assert FROZEN_CORPUS_SHA in text
    assert "88 files / 491,997 B" in text


@pytest.mark.parametrize("package", ["tree-sitter", "tree-sitter-python"])
def test_document_names_the_installed_grammar_versions(package: str) -> None:
    pinned = f"`{package}` {version(package)}"
    assert pinned in "\n".join(_doc_lines()), f"docs/decisions.md does not mention {pinned}"


@pytest.mark.parametrize("kind", [kind.value for kind in SpanKind])
def test_document_names_every_span_kind(kind: str) -> None:
    assert f"`{kind}`" in "\n".join(_doc_lines()), f"docs/decisions.md does not explain {kind!r}"


def test_document_names_the_chunk_cap() -> None:
    assert f"cap {DEFAULT_MAX_CHUNK_CHARS} characters" in "\n".join(_doc_lines())


@pytest.mark.parametrize("code", [s.value for s in Strategy] + [r.value for r in FallbackReason])
def test_document_names_every_strategy_and_fallback_reason(code: str) -> None:
    assert f"`{code}`" in "\n".join(_doc_lines()), f"docs/decisions.md does not explain {code!r}"


def test_document_names_the_node_id_namespace() -> None:
    assert str(NODE_ID_NAMESPACE) in "\n".join(_doc_lines())


def test_document_names_the_chunk_manifest_and_its_figures() -> None:
    text = "\n".join(_doc_lines())
    manifest = json.loads(CHUNK_MANIFEST_PATH.read_text(encoding="utf-8"))
    report = manifest["report"]

    assert "`tests/fixtures/chunk_manifest.json`" in text
    assert manifest["corpus"]["commit"] in text
    assert manifest["digest"]["corpus"] in text
    assert f"{report['documents']} \u2192 {report['nodes']} nodes" in text  # \u2192: arrow
    assert f"{report['forced']} forced" in text


def test_document_names_the_embedding_recipe_and_the_pinned_store_versions() -> None:
    from src.indexing.embeddings import recipe_for

    text = "\n".join(_doc_lines())
    recipe = recipe_for(config.DEFAULT_EMBEDDING_MODEL)

    assert recipe.fingerprint() in text
    assert all(digest in text for digest in recipe.verified_digests)
    assert f"`{recipe.document_prefix}`" in text
    assert f"`{recipe.query_prefix}`" in text
    for package in ("chromadb", "llama-index-vector-stores-chroma"):
        assert f"`{package}=={version(package)}`" in text


def test_document_names_the_step5_7_exit_codes_golden_file_and_targets() -> None:
    from src.evaluation.retrieval import GOLDEN_VERSION
    from src.indexing.build_index import ExitCode

    text = "\n".join(_doc_lines())

    assert f"`IncompatibleIndexError` (exit {ExitCode.INDEX_INCOMPATIBLE.value})" in text
    assert f"`StaleIndexError` (exit {ExitCode.INDEX_STALE.value})" in text
    assert f'{{"version": {GOLDEN_VERSION}, "queries"' in text
    for name in (
        "`eval/retrieval_golden.json`",
        "`make test-index-corpus`",
        "`make eval-retrieval`",
    ):
        assert name in text


def test_document_names_the_phase4_pins_exit_codes_and_targets() -> None:
    """Section 15 must follow the code: the reranker pins, the new exit codes and targets."""
    from src.indexing.build_index import ExitCode

    text = "\n".join(_doc_lines())

    assert config.RERANK_MODEL in text
    assert config.RERANK_REVISION in text
    for pinned in config.RERANK_FILES:
        assert pinned.sha256 in text
        assert f"{pinned.size:,} B" in text
    for code in (
        ExitCode.USAGE,
        ExitCode.INDEX_STALE,
        ExitCode.RERANKER_UNAVAILABLE,
        ExitCode.TELEMETRY_CONTROL,
        ExitCode.RERANKER_INFERENCE,
    ):
        assert f"| {code.value} | `" in text  # a row of the 15.7 table, not any "| 2 |"
    for name in (
        "`eval/retrieval_golden_v2.json`",
        "`eval/retrieval_baseline_v2.json`",
        "`make golden-check`",
        "`make provision-reranker`",
        "`make audit-reranker`",
        "`ORT_DISABLE_TELEMETRY=1`",
    ):
        assert name in text


def test_document_names_the_phase4_steps5_7_default_targets_and_records() -> None:
    """Section 16 must follow the code: the default mode, the switch, targets and records."""
    text = "\n".join(_doc_lines())

    assert f"| `{config.DEFAULT_RETRIEVAL_MODE}` (**default**) |" in text
    for mode in config.RETRIEVAL_MODES:
        assert f"`{mode}`" in text
    for name in (
        "`RETRIEVAL_MODE`",
        "`configure_local_models()`",
        "`make retrieve",
        "`make ablation`",
        "`make freeze-retrieval`",
        "`make key-test`",
        "`eval/retrieval_ablation_dev.json`",
        "`eval/retrieval_frozen.json`",
    ):
        assert name in text


def test_document_names_the_phase5_exit_codes_settings_and_policies() -> None:
    """Section 17 must follow the code: the generation exit codes, settings and policies."""
    from src.generation.prompt import ABSTAIN_MARKER
    from src.indexing.build_index import ExitCode

    text = "\n".join(_doc_lines())

    for code, error in (
        (ExitCode.GENERATION_TIMEOUT, "GenerationTimeoutError"),
        (ExitCode.CONTEXT_BUDGET, "ContextBudgetError"),
        (ExitCode.INVALID_RESPONSE, "InvalidResponseError"),
    ):
        assert f"| {code.value} | `{error}` |" in text  # a row of the 17.4 table
    for name, default in (
        ("GENERATION_CONTEXT_TOKENS", config.DEFAULT_GENERATION_CONTEXT_TOKENS),
        ("MAX_QUESTION_CHARS", config.DEFAULT_MAX_QUESTION_CHARS),
        ("GENERATION_SEED", config.DEFAULT_GENERATION_SEED),
    ):
        assert f"| `{name}` | {default} |" in text
    assert (
        "| `NUM_PREDICT_EXPLAIN` / `NUM_PREDICT_CODE` | "
        f"{config.DEFAULT_NUM_PREDICT_EXPLAIN} / {config.DEFAULT_NUM_PREDICT_CODE} |"
    ) in text
    assert (
        "| `FIRST_TOKEN_TIMEOUT_EXPLAIN` / `FIRST_TOKEN_TIMEOUT_CODE` | "
        f"{config.DEFAULT_FIRST_TOKEN_TIMEOUT_EXPLAIN:g} / "
        f"{config.DEFAULT_FIRST_TOKEN_TIMEOUT_CODE:g} s |"
    ) in text
    assert (
        "| `GENERATION_TIMEOUT_EXPLAIN` / `GENERATION_TIMEOUT_CODE` | "
        f"{config.DEFAULT_GENERATION_TIMEOUT_EXPLAIN:g} / "
        f"{config.DEFAULT_GENERATION_TIMEOUT_CODE:g} s |"
    ) in text
    for name in (
        f"`{ABSTAIN_MARKER}`",
        "`truncate:false`",
        "`truncate_guard`",
        "`get_llm()`",
        "`eval/generation_golden.example.json`",
    ):
        assert name in text


def test_the_appendix_rows_r7_to_r11_live_in_the_appendix_only() -> None:
    """Phase 4 had put five Appendix rows inside the 9.11 risk register (owner's item)."""
    lines = _doc_lines()
    appendix = lines.index("## Appendix: Evidence and reproduction")

    for prefix in (
        "| R7 | `printf '%s\\n' '<question>' \\| make retrieve",  # stdin since Phase 5
        "| R8 | `make ablation`",
        "| R9 | `make freeze-retrieval`",
        "| R10 | `make test-integration` |",
        "| R11 | From a new `mktemp -d` folder, synthetic repository",
    ):
        found = [i for i, line in enumerate(lines) if line.startswith(prefix)]
        assert len(found) == 1, prefix
        assert found[0] > appendix, prefix
    start = next(i for i, line in enumerate(lines) if line.startswith("**9.11 Risk register"))
    header = lines[start + 2]
    rows = []
    for line in lines[start + 4 :]:
        if not line.startswith("|"):
            break
        rows.append(line)
    assert header == "| # | Risk | Evidence | Recommendation |"
    assert [row.split(" | ")[0] for row in rows] == [f"| R{n}" for n in range(1, 14)]
    assert all(row.count("|") == header.count("|") for row in rows)


def test_document_names_the_phase5_steps6_8_targets_exit_and_records() -> None:
    """Section 18 must follow the code: the new targets, exit 130 and the evaluation records."""
    from src.generation import cli

    text = "\n".join(_doc_lines())

    assert f"| {cli.INTERRUPTED} | `INTERRUPTED` |" in text
    for name in (
        "`make ask`",
        "`make generation-check`",
        "`make eval-generation",
        "`make freeze-generation`",
        "`make key-test-generation",
        "`eval/generation_golden.json`",
        "`eval/generation_frozen.json`",
        "`eval/generation_verdict.json`",
        "`--show-prompt`",
        "`--review-dir`",
        "`answer_question(",
    ):
        assert name in text, name


def test_document_names_the_code_mode_amendment_and_the_v2_records() -> None:
    """Section 19 must follow the scoring: the amended verdict, its code metric, the v2 records."""
    from src.evaluation import generation

    text = "\n".join(_doc_lines())

    assert "2026-12-03" in generation.OWNER_TARGET_TEXT
    for name in (
        "`owner_verdict`",
        "`owner_verdict_code`",
        "`--require-holdout`",
        "`eval/generation_golden_v2.json`",
        "`eval/generation_frozen_v2.json`",
        "`eval/generation_verdict_v2.json`",
        "**19.6 The owner's amendment of code mode**",
    ):
        assert name in text, name


def test_document_names_the_phase6_targets_settings_and_modules() -> None:
    """Section 20 must follow the code: make targets, settings, modules and the event schema."""
    from src.api import errors, settings

    text = "\n".join(_doc_lines())

    for name in (
        "`make check-fingerprint`",
        "`API_HOST`",
        "`API_PORT`",
        "`API_URL`",
        "`API_ENABLE_INDEX`",
        "`API_INDEX_TOKEN_FILE`",
        "`API_ALLOW_NON_LOOPBACK=1`",
        "`.streamlit/config.toml`",
        "`queued{position}`",
        "`final{result}`",
        "`OriginCheck`",
        "`make provision-docs-ui`",
        "`config/docs_ui.json`",
        "`scripts/net_audit.py`",
        "`src/api/docs_ui.py`",
    ):
        assert name in text, name
    for code in errors.OWN_CODES - {"NOT_FOUND", "METHOD_NOT_ALLOWED"}:
        assert code in text, code
    assert settings.DEFAULT_API_HOST == "127.0.0.1"
    assert "make api" in text
    assert "make ui" in text


def test_document_names_the_phase7_targets_formats_modules_and_causes() -> None:
    """Section 21 must follow the code: make targets, file formats, modules and NaN causes."""
    from src.evaluation import ragas_record, ragas_references, ragas_variant
    from src.evaluation.ragas_scoring import CAUSES

    text = "\n".join(_doc_lines())

    for name in (
        "`make ragas-check`",
        "`ragas-generate`",
        "`ragas-judge`",
        "`ragas-compare`",
        "`ragas-report`",
        "`RAGAS_DO_NOT_TRACK=true`",
        f"`{ragas_references.FORMAT}`",
        f"`{ragas_record.RECORD_FORMAT}`",
        f"`{ragas_variant.VARIANT_FORMAT}`",
        "`strictness=1`",
        "`8428bafe…`",
    ):
        assert name in text, name
    modules = (
        "ragas_references", "judge", "ragas_env", "ragas_capture", "ragas_variant",
        "ragas_state", "ragas_scoring", "ragas_eval", "ragas_metrics", "ragas_record",
        "ragas_protocol", "ragas_stats", "ragas_compare", "ragas_report", "ragas_provenance",
    )  # fmt: skip
    for module in modules:
        assert f"`{module}.py`" in text, module
    for cause in CAUSES:
        assert f"`{cause}`" in text, cause

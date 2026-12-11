"""Structure contract: every scaffolded module imports as ``src.<package>.<module>``.

Later phases import from these exact paths (e.g. ``from src.config import ...``),
so a renamed or missing module should fail here, not deep inside a later phase.
"""

import importlib

import pytest

SCAFFOLDED_MODULES: tuple[str, ...] = (
    "src",
    "src.config",
    "src.ingestion.loader",
    "src.ingestion.chunker",
    "src.indexing.embeddings",
    "src.indexing.vector_store",
    "src.retrieval.retriever",
    "src.retrieval.reranker",
    "src.generation.llm",
    "src.generation.prompt",
    "src.api.main",
    "src.api.schemas",
    # Phase 3 (Steps 1-4, appended)
    "src.indexing.build_index",
    "src.indexing.manifest",
    "src.ingestion.digest",
    "src.ingestion.repo_head",
    # Phase 3 (Steps 5-7, appended)
    "src.indexing.loading",
    "src.indexing.search",
    "src.evaluation.retrieval",
    # Phase 4 (Steps 1-4, appended)
    "src.evaluation.relevance",
    "src.retrieval.filters",
    "src.retrieval.ort_loader",
    "src.retrieval.code_tokenizer",
    "src.retrieval.bm25",
    "src.retrieval.fusion",
    "src.retrieval.hybrid",
    # Phase 4 (Steps 5-7, appended)
    "src.settings",
    "src.retrieval.cli",
    "src.evaluation.ablation",
    "src.evaluation.key_test",
    # Phase 5 (Steps 1-5, appended)
    "src.generation.types",
    "src.generation.verdict",
    # Phase 5 (Steps 6-8, appended)
    "src.generation.answer",
    "src.generation.render",
    "src.generation.cli",
    "src.evaluation.generation_golden",
    "src.evaluation.generation",
    # Phase 6 (Steps 1-5, appended): the API package (src.api.main/schemas were scaffolded)
    "src.api.settings",
    "src.api.errors",
    "src.api.mapping",
    "src.api.state",
    "src.api.gate",
    "src.api.logs",
    "src.api.middleware",
    "src.api.service",
    "src.api.streaming",
    "src.api.__main__",
    # Phase 6 (Step 6-7 and closure, appended): the self-hosted /docs
    "src.api.docs_ui",
    # Phase 7 (Steps 1-5, appended): the RAGAS harness, no longer a scaffold
    "src.evaluation.ragas_references",
    "src.evaluation.ragas_eval",
    "src.evaluation.ragas_env",
    "src.evaluation.judge",
    "src.evaluation.ragas_capture",
    "src.evaluation.ragas_variant",
    "src.evaluation.ragas_state",
    "src.evaluation.ragas_scoring",
    "src.evaluation.ragas_metrics",
    "src.evaluation.ragas_record",
    "src.evaluation.ragas_adapter",
    # Phase 7 (Steps 6-7, appended): protocol, statistics, comparison, report, provenance
    "src.evaluation.ragas_protocol",
    "src.evaluation.ragas_stats",
    "src.evaluation.ragas_compare",
    "src.evaluation.ragas_report",
    "src.evaluation.ragas_provenance",
)


@pytest.mark.parametrize("module_name", SCAFFOLDED_MODULES)
def test_scaffolded_module_is_importable(module_name: str) -> None:
    module = importlib.import_module(module_name)

    assert module.__name__ == module_name

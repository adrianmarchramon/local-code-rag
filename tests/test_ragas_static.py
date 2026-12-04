"""Phase 7: static rules over ``src/`` (AST), so no default LLM or embedder is reachable.

* ``ragas`` is imported only in ``src/evaluation/ragas_adapter.py``, and there only from the
  collections API and the base classes: never ``ragas.metrics`` (the deprecated API), never
  ``evaluate``/``aevaluate`` (which build an ``OpenAI()`` client when no judge is given, and
  write a user ID under ``HOME``), never ``llm_factory``/``embedding_factory`` or the LangChain
  wrappers.
* ``langchain*``, ``langsmith``, ``openai`` and ``instructor`` are never imported in ``src/``,
  directly or through ``importlib.import_module``.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
ADAPTER = SRC / "evaluation" / "ragas_adapter.py"
FORBIDDEN_ROOTS = ("langchain", "langchain_core", "langchain_community", "langchain_openai",
                   "langchain_ollama", "langchain_classic", "langgraph", "langsmith", "openai",
                   "instructor")  # fmt: skip
FORBIDDEN_NAMES = frozenset(
    {
        "evaluate",
        "aevaluate",
        "llm_factory",
        "embedding_factory",
        "LangchainLLMWrapper",
        "LangchainEmbeddingsWrapper",
    }
)


def _root(module: str) -> str:
    return module.split(".", 1)[0]


def findings(source: str, *, is_adapter: bool) -> list[str]:
    """Every rule broken by ``source`` (one message per breach)."""
    found: list[str] = []
    ragas_aliases: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if _root(alias.name) in FORBIDDEN_ROOTS:
                    found.append(f"imports {alias.name}")
                if _root(alias.name) == "ragas":
                    ragas_aliases.add(alias.asname or "ragas")
                    if not is_adapter:
                        found.append(f"imports {alias.name} outside the adapter")
                    elif alias.name in ("ragas", "ragas.metrics"):
                        found.append(f"imports {alias.name} (only the collections API)")
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            if _root(node.module) in FORBIDDEN_ROOTS:
                found.append(f"imports from {node.module}")
            if _root(node.module) == "ragas":
                if not is_adapter:
                    found.append(f"imports from {node.module} outside the adapter")
                if node.module == "ragas.metrics":
                    found.append("imports from ragas.metrics (deprecated; use collections)")
                found += [
                    f"imports {a.name} from {node.module}"
                    for a in node.names
                    if a.name in FORBIDDEN_NAMES
                ]
        elif isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_NAMES:
            if isinstance(node.value, ast.Name) and node.value.id in ragas_aliases:
                found.append(f"uses {node.value.id}.{node.attr}")
        elif isinstance(node, ast.Call) and node.args:
            target = node.func
            name = target.attr if isinstance(target, ast.Attribute) else getattr(target, "id", "")
            first = node.args[0]
            if (
                name == "import_module"
                and isinstance(first, ast.Constant)
                and isinstance(first.value, str)
            ):
                module = first.value
                if _root(module) in FORBIDDEN_ROOTS or (
                    _root(module) == "ragas" and not is_adapter
                ):
                    found.append(f"import_module({module!r})")
    return found


def test_src_follows_the_rules() -> None:
    problems = []
    for path in sorted(SRC.rglob("*.py")):
        for message in findings(path.read_text(encoding="utf-8"), is_adapter=path == ADAPTER):
            problems.append(f"{path.relative_to(ROOT)}: {message}")
    assert problems == []


@pytest.mark.parametrize(
    ("source", "is_adapter"),
    [
        ("import ragas", False),
        ("from ragas.metrics.collections import Faithfulness", False),
        ("import ragas", True),
        ("from ragas import evaluate", True),
        ("from ragas.metrics import Faithfulness", True),
        ("from ragas.llms import llm_factory", True),
        ("from ragas.embeddings.base import embedding_factory", True),
        ("import ragas.metrics.collections as c\nimport ragas as r\nr.evaluate(x)", True),
        ("import openai", True),
        ("from langchain_ollama import ChatOllama", True),
        ("from langsmith import Client", False),
        ("import instructor", True),
        ("import importlib\nimportlib.import_module('langchain_core')", False),
        ("import importlib\nimportlib.import_module('ragas')", False),
    ],
)
def test_the_rules_catch_each_breach(source: str, is_adapter: bool) -> None:
    assert findings(source, is_adapter=is_adapter) != []


@pytest.mark.parametrize(
    "source",
    [
        "from ragas.metrics.collections import ContextPrecision, ContextRecall, Faithfulness",
        "from ragas.llms.base import InstructorBaseRagasLLM",
        "from ragas.embeddings.base import BaseRagasEmbedding",
        "import importlib\nimportlib.import_module('src.evaluation.ragas_adapter')",
    ],
)
def test_the_adapter_may_use_the_collections_api_and_the_base_classes(source: str) -> None:
    assert findings(source, is_adapter=True) == []

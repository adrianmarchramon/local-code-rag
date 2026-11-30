"""Phase 4, Step 3: static fence. Only ``src/retrieval/ort_loader.py`` may import onnxruntime.

Walks every Python file in ``src/``, ``tests/`` and ``scripts/`` (AST, never executing it).
An ``import onnxruntime`` / ``from onnxruntime ...`` statement, or an
``importlib.import_module("onnxruntime...")`` / ``__import__("onnxruntime...")`` call,
anywhere else is a failure. So are ``huggingface_hub`` imports and any ``from_pretrained``
attribute (they download from the Hub). The one exception is the audit's negative-control
child, which imports onnxruntime unfenced on purpose, only inside a network-less sandbox.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
ROOTS = ("src", "tests", "scripts")
LOADER = "src/retrieval/ort_loader.py"
NEGATIVE_CONTROL = "scripts/audit_child_unfenced.py"
ALLOWED_ORT = frozenset({LOADER, NEGATIVE_CONTROL})


def _python_files() -> list[Path]:
    return sorted(
        p for root in ROOTS if (REPO_ROOT / root).is_dir() for p in (REPO_ROOT / root).rglob("*.py")
    )


def _findings(source: str) -> list[str]:
    found: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or ""]
        elif (
            isinstance(node, ast.Call)
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
            and (
                (isinstance(node.func, ast.Attribute) and node.func.attr == "import_module")
                or (isinstance(node.func, ast.Name) and node.func.id == "__import__")
            )
        ):
            names = [node.args[0].value]
        elif isinstance(node, ast.Attribute) and node.attr == "from_pretrained":
            found.append(f"from_pretrained (line {node.lineno})")
            continue
        else:
            continue
        for name in names:
            top = name.split(".")[0]
            if top in {"onnxruntime", "huggingface_hub"}:
                found.append(f"{top} (line {node.lineno})")
    return found


def test_the_fence_detector_catches_every_form() -> None:
    sample = (
        "import onnxruntime\nfrom onnxruntime import InferenceSession\n"
        "import importlib\nimportlib.import_module('onnxruntime.capi')\n__import__('onnxruntime')\n"
        "import huggingface_hub\nTokenizer.from_pretrained('x')\n"
    )
    assert len(_findings(sample)) == 6
    assert _findings("import onnx_tools\nx = 'import onnxruntime'\n") == []


def test_only_the_loader_imports_onnxruntime_and_nothing_reaches_the_hub() -> None:
    offenders = {}
    for path in _python_files():
        relative = path.relative_to(REPO_ROOT).as_posix()
        found = _findings(path.read_text(encoding="utf-8"))
        if relative in ALLOWED_ORT:
            found = [f for f in found if not f.startswith("onnxruntime")]
        if found:
            offenders[relative] = found

    assert offenders == {}


@pytest.mark.parametrize("relative", [LOADER])
def test_the_loader_does_import_it(relative: str) -> None:
    source = (REPO_ROOT / relative).read_text(encoding="utf-8")

    assert any(f.startswith("onnxruntime") for f in _findings(source))

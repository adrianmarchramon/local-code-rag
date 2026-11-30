"""Phase 4, Step 3: the telemetry fence around onnxruntime, against a FAKE onnxruntime.

The real library is never imported here (``tests/test_vector_store.py`` requires it to be
absent from the pytest process, and importing it unfenced would start its uploader). A fake
package written to ``tmp_path`` (never under ``tests/``, where it would shadow the real one)
records the value of ``ORT_DISABLE_TELEMETRY`` at the moment it is imported; each case runs
in a fresh interpreter with an explicit environment.
"""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
FAKE = textwrap.dedent(
    """
    import os
    SEEN = os.environ.get("ORT_DISABLE_TELEMETRY")
    SEVERITY = None
    def set_default_logger_severity(level):
        global SEVERITY
        SEVERITY = level
    def get_version_string():
        return "fake"
    """
)
CHILD = textwrap.dedent(
    """
    import json, os, sys
    sys.path[:0] = [sys.argv[1], sys.argv[2]]
    if sys.argv[3] == "preimport":
        import onnxruntime  # deliberately unfenced: the loader must refuse
    import src.retrieval.ort_loader as loader
    from src.errors import TelemetryControlError
    try:
        first = loader.load_onnxruntime()
        second = loader.load_onnxruntime()
    except TelemetryControlError:
        print(json.dumps({"error": "TelemetryControlError"}))
        raise SystemExit(0)
    module = sys.modules["onnxruntime"]
    print(json.dumps({
        "seen": module.SEEN,
        "severity": module.SEVERITY,
        "same": first is second,
        "env": os.environ.get("ORT_DISABLE_TELEMETRY"),
    }))
    """
)


def _run(tmp_path: Path, mode: str, env_value: str | None) -> dict[str, object]:
    fake_root = tmp_path / "fake"
    (fake_root / "onnxruntime").mkdir(parents=True, exist_ok=True)
    (fake_root / "onnxruntime" / "__init__.py").write_text(FAKE, encoding="utf-8")
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "XDG_CACHE_HOME": str(tmp_path / "c")}
    if env_value is not None:
        env["ORT_DISABLE_TELEMETRY"] = env_value
    done = subprocess.run(  # noqa: S603 (fixed argv: this interpreter and a literal script)
        [sys.executable, "-B", "-I", "-c", CHILD, str(fake_root), str(REPO_ROOT), mode],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    result: dict[str, object] = json.loads(done.stdout)
    return result


@pytest.mark.parametrize("env_value", [None, "0", "1"], ids=["unset", "hostile_0", "already_1"])
def test_the_switch_is_on_before_onnxruntime_is_imported(
    tmp_path: Path, env_value: str | None
) -> None:
    result = _run(tmp_path, "fenced", env_value)

    assert result == {"seen": "1", "severity": 3, "same": True, "env": "1"}


def test_an_onnxruntime_imported_before_the_loader_is_refused(tmp_path: Path) -> None:
    assert _run(tmp_path, "preimport", "1") == {"error": "TelemetryControlError"}
    assert _run(tmp_path, "preimport", None) == {"error": "TelemetryControlError"}


def test_importing_every_src_module_never_imports_onnxruntime(tmp_path: Path) -> None:
    probe = textwrap.dedent(
        """
        import importlib, json, pkgutil, sys
        sys.path.insert(0, sys.argv[1])
        import src
        names = sorted(m.name for m in pkgutil.walk_packages(src.__path__, "src."))
        for name in names:
            importlib.import_module(name)
        print(json.dumps({"modules": len(names), "onnxruntime": "onnxruntime" in sys.modules}))
        """
    )
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "XDG_CACHE_HOME": str(tmp_path / "c")}
    done = subprocess.run(  # noqa: S603 (fixed argv: this interpreter and a literal script)
        [sys.executable, "-B", "-I", "-c", probe, str(REPO_ROOT)],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
        check=False,
    )

    assert done.returncode == 0, done.stderr[-2000:]
    result = json.loads(done.stdout)
    assert result["onnxruntime"] is False
    assert result["modules"] > 40
    assert not (tmp_path / "c").exists()  # nothing wrote a telemetry cache either

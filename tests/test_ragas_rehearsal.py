"""Phase 7, Steps 6-7 (B5): the owner's runs rehearsed end to end, hermetically, through ``make``.

A synthetic repository, a synthetic golden file and references, and the fake Ollama on loopback
(no model, no weights): the same ``make`` targets and the same order as the owner's guide.

1. baseline: ``ragas-generate``, then ``ragas-judge`` interrupted by ``--max-hours 0`` (exit 1)
   and resumed (two sessions in the record). Through ``make`` any failing code becomes make's
   own 2: the CLI's code is the ``Error N`` of make's last line (and the ``RESULT`` line);
2. probe: ``ragas-judge --captures-from <baseline run> --probe``;
3. variant: ``ragas-generate --variant eval/ragas_variant_topn8_ctx3200.json``, ``ragas-judge``;
4. ``ragas-compare`` (a verdict, exit 0) and ``ragas-report`` (twice, the same bytes);
5. refused: the arms swapped (13), an existing record (2).

Asserted: exit codes, the record structure, the sentinel nowhere (outputs, records, report),
the holdout never by ID in the comparison or the report, nothing under the temporary ``HOME``.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import fake_ollama
import pytest
from fake_ollama import FakeOllama
from synthetic_generation_repo import FILES

from src.indexing.embeddings import NOMIC_EMBED_TEXT_V15_DIGEST

ROOT = Path(__file__).resolve().parents[1]
HEAD = "2" * 40
SENTINEL = "SENTINEL_rehearsal_8c1"
HOLDOUT_ID = "zz-hold-rehearsal"
VARIANT_FILE = "eval/ragas_variant_topn8_ctx3200.json"  # relative: the repository path has a space

QUESTIONS = [
    ("syn-a", "dev", "en", "explain", f"How is a celsius value converted to kelvin {SENTINEL}?"),
    ("syn-b", "dev", "es", "identifier", f"¿Qué función da formato a una temperatura {SENTINEL}?"),
    (HOLDOUT_ID, "holdout", "en", "explain", f"Where are ledger rows archived {SENTINEL}?"),
    ("syn-c", "dev", "en", "identifier", f"Which function stores ledger rows {SENTINEL}?"),
    ("syn-d", "dev", "es", "explain", f"¿Cómo se despliega la aplicación {SENTINEL}?"),
]


def _tool(name: str) -> str:
    path = shutil.which(name)
    assert path is not None, f"{name} is required"
    return path


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeOllama]:
    # the index's embedding recipe accepts only its verified digest (Phase 3)
    monkeypatch.setattr(fake_ollama, "EMBED_DIGEST", NOMIC_EMBED_TEXT_V15_DIGEST)
    with FakeOllama() as server:
        yield server


def _setup(tmp: Path, base_url: str) -> tuple[dict[str, str], dict[str, Path]]:
    repo = tmp / "repo"
    for relative, text in FILES.items():
        (repo / relative).parent.mkdir(parents=True, exist_ok=True)
        (repo / relative).write_text(text, encoding="utf-8")
    (repo / ".git").mkdir()
    (repo / ".git" / "HEAD").write_text(HEAD + "\n", encoding="ascii")
    rules = tmp / "rules"
    rules.write_text("", encoding="utf-8")
    golden = tmp / "golden.json"
    golden.write_text(json.dumps({
        "format": "local-code-rag/generation-golden", "version": 1, "corpus_commit": HEAD,
        "queries": [
            {"id": i, "split": s, "lang": lang, "kind": k, "mode": "explain", "query": q,
             "expect_abstention": False, "expected_files": ["src/units/convert.py"]}
            for i, s, lang, k, q in QUESTIONS
        ],
    }), encoding="utf-8")  # fmt: skip
    references = tmp / "references.json"
    references.write_text(json.dumps({
        "format": "local-code-rag/ragas-references", "version": 1,
        "golden_sha256": hashlib.sha256(golden.read_bytes()).hexdigest(),
        "references": [{"id": i, "sentences": [f"{SENTINEL} fact one.", "Fact two."]}
                       for i, *_ in QUESTIONS],
    }), encoding="utf-8")  # fmt: skip
    home = tmp / "home"
    home.mkdir()
    env = {
        "PATH": f"{Path(_tool('uv')).parent}:{Path(_tool('make')).parent}:/usr/bin:/bin",
        "HOME": str(home),
        "LC_ALL": "C.UTF-8",
        "OLLAMA_BASE_URL": base_url,
        "REPO_PATH": str(repo),
        "INGEST_IGNORE_FILE": str(rules),
        "VECTOR_STORE_DIR": str(tmp / "vs"),
        "ORT_DISABLE_TELEMETRY": "1",
        "UV_CACHE_DIR": str(tmp / "uv-cache"),  # uv's own cache, so HOME shows only the runtime's
    }
    paths = {"repo": repo, "rules": rules, "golden": golden, "references": references}
    paths |= {"frozen": tmp / "frozen.json", "home": home}
    return env, paths


def _python(args: list[str], env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603  # uv with constant flags, the project's modules
        [_tool("uv"), "run", "--locked", "--offline", "python", *args],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=600, check=False,
    )  # fmt: skip


def _make(target: str, flags: str, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    variable = "RAGAS_" + target.removeprefix("ragas-").upper() + "_FLAGS"
    return subprocess.run(  # noqa: S603  # make with constant targets; paths without spaces
        [_tool("make"), "-s", "--no-print-directory", target, "RAGAS_INHIBIT=",
         f"{variable}={flags}"],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=900, check=False,
    )  # fmt: skip


def _read(path: Path) -> dict[str, Any]:
    body: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return body


def test_the_owners_runs_rehearsed_through_make(tmp_path: Path, fake: FakeOllama) -> None:
    env, p = _setup(tmp_path, fake.base_url)
    built = _python(["-m", "src.indexing.build_index", "--repo", str(p["repo"]),
                     "--rules-file", str(p["rules"])], env)  # fmt: skip
    assert built.returncode == 0, built.stdout[-400:]
    froze = _python(["-m", "src.evaluation.generation", "--freeze", "--frozen", str(p["frozen"]),
                     "--golden", str(p["golden"]), "--repo", str(p["repo"]),
                     "--rules-file", str(p["rules"])], env)  # fmt: skip
    assert froze.returncode == 0, froze.stdout[-400:]
    common = f"--golden {p['golden']} --frozen {p['frozen']}"
    runs = {arm: tmp_path / "runs" / arm for arm in ("baseline", "probe", "variant")}
    records = {arm: tmp_path / f"record_{arm}.json" for arm in runs}
    judge = f"{common} --references {p['references']}"
    outputs: list[str] = []

    def step(target: str, flags: str, expected: int) -> str:
        done = _make(target, flags, env)
        outputs.append(done.stdout + done.stderr)
        # make itself exits 2 on any failing recipe; the CLI's own code is in "Error N"
        found = re.search(r"\] Error (\d+)$", done.stderr.strip())
        code = done.returncode if done.returncode == 0 or found is None else int(found[1])
        assert code == expected, (target, done.stdout[-800:], done.stderr[-800:])
        return done.stdout

    # 1. baseline: stage 1, stage 2 interrupted by its time budget, then resumed
    step("ragas-generate", f"{common} --run-dir {runs['baseline']}", 0)
    cut = f"{judge} --run-dir {runs['baseline']} --record {records['baseline']} --max-hours 0"
    assert "RESULT: INCOMPLETE" in step("ragas-judge", cut, 1)
    assert not records["baseline"].exists()
    step("ragas-judge", f"{judge} --run-dir {runs['baseline']} --record {records['baseline']}", 0)
    baseline = _read(records["baseline"])
    assert baseline["partial"] is False
    assert baseline["provenance"]["sessions"] == 2
    assert baseline["provenance"]["perturbation"] == "none"

    # 2. the probe on the baseline's captures, into a new run directory
    probe = (f"{judge} --run-dir {runs['probe']} --captures-from {runs['baseline']} --probe "
             f"--record {records['probe']}")  # fmt: skip
    step("ragas-judge", probe, 0)
    noise = _read(records["probe"])
    assert noise["provenance"]["probe"] is True
    assert noise["provenance"]["captures_sha256"] == baseline["provenance"]["captures_sha256"]
    assert [s["id"] for s in noise["samples"]] == ["syn-a", "syn-b", "syn-c"]

    # 3. the declared variant
    step("ragas-generate", f"{common} --run-dir {runs['variant']} --variant {VARIANT_FILE}", 0)
    step("ragas-judge", f"{judge} --run-dir {runs['variant']} --record {records['variant']}", 0)
    variant = _read(records["variant"])
    assert variant["provenance"]["variant"] == "topn8-ctx3200"
    for key in ("harness_sha256", "protocol_sha256", "fingerprint_sha256", "ollama_version"):
        assert variant["provenance"][key] == baseline["provenance"][key], key

    # 4. compare and report: a verdict (4 pairs: fewer than the minimum, so inconclusive)
    arms = (f"--baseline {records['baseline']} --variant {records['variant']} "
            f"--noise {records['probe']}")  # fmt: skip
    compared = step("ragas-compare", arms, 0)
    assert "VERDICT: inconclusive" in compared
    report = tmp_path / "report.md"
    step("ragas-report", f"{arms} --out {report}", 0)
    first = report.read_bytes()
    step("ragas-report", f"{arms} --out {report}", 0)
    assert report.read_bytes() == first

    # 5. refused: the arms swapped (not comparable), an existing record (never overwritten)
    swapped = (f"--baseline {records['variant']} --variant {records['baseline']} "
               f"--noise {records['probe']}")  # fmt: skip
    assert "differs:" in step("ragas-compare", swapped, 13)
    step("ragas-judge", f"{judge} --run-dir {runs['variant']} --record {records['variant']}", 2)

    texts = [*outputs, first.decode(), *(r.read_text() for r in records.values())]
    assert not any(SENTINEL in text for text in texts)
    assert HOLDOUT_ID not in compared
    assert HOLDOUT_ID not in first.decode()
    assert [f for f in p["home"].rglob("*") if f.is_file()] == []

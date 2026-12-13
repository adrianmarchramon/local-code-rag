"""Phase 8, B6: every claim and figure in ``README.md`` is tied to its source (G6).

Sources: ``src/config.py``, ``ollama/Modelfile``, ``compose.yaml``, ``docker/prepare.sh``, the
``Makefile``, ``LICENSE``, ``pyproject.toml``, ``uv.lock``, ``docs/phase8_plan.md``,
``docs/decisions.md`` (its dates, its sections and section 22, the Phase 8 measurements) and,
from ``eval/ragas_report.md``, only its verdict line and its "The four metrics" section, read by
a parser that never looks past them. Failure messages name metrics and files, never content
from ``eval/``.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Final

import pytest

from src import config

ROOT: Final = Path(__file__).resolve().parents[1]
README: Final = ROOT / "README.md"
GIF: Final = ROOT / "docs" / "demo.gif"
GIF_LIMIT: Final = 5 * 1024 * 1024
ARCHITECTURE: Final = ROOT / "docs" / "images" / "architecture.png"
# The image cannot be read by a test, so the version whose labels were checked by eye against the
# Mermaid block (2026-12-13, docs/decisions.md 22.7) is pinned: replacing it means checking again.
ARCHITECTURE_SHA256: Final = "2abe93f662786b7a2e0dd39a77dca7a39dc680b387a8f54636cacc3dc8facb0b"
METRICS: Final = ("context_precision", "context_recall", "faithfulness", "answer_relevancy")


def _readme() -> str:
    return README.read_text(encoding="utf-8")


def _section(text: str, heading: str) -> str:
    start = text.index(f"\n{heading}\n") + len(heading) + 2
    level = heading.split(" ", 1)[0]
    following = re.search(rf"^{level} ", text[start:], flags=re.MULTILINE)
    body = text[start : start + following.start()] if following else text[start:]
    return re.sub(r"\n---\s*$", "\n", body)  # the rule between sections is not their content


def _mermaid(text: str) -> str:
    blocks = re.findall(r"```mermaid\n(.*?)```", text, flags=re.DOTALL)
    assert len(blocks) == 1
    return str(blocks[0])


def _decisions_22() -> str:
    text = (ROOT / "docs" / "decisions.md").read_text(encoding="utf-8")
    return _section(text, "## 22. Phase 8 — Packaging and presentation")


def _ragas_baseline() -> tuple[str, dict[str, str]]:
    """The verdict and the baseline column, from the two parts of the report README may use."""
    lines = (ROOT / "eval" / "ragas_report.md").read_text(encoding="utf-8").splitlines()
    verdicts = [line for line in lines if line.startswith("Verdict `")]
    assert len(verdicts) == 1, "ragas_report.md: one verdict line"
    verdict = verdicts[0].split("`")[1]
    start = lines.index("## The four metrics")
    end = next(i for i in range(start + 1, len(lines)) if lines[i].startswith("## "))
    values: dict[str, str] = {}
    for line in lines[start:end]:
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if cells and cells[0] in METRICS:
            values[cells[0]] = cells[3]  # "Baseline (valid/n)"
    assert set(values) == set(METRICS), "ragas_report.md: the four metrics, baseline column"
    return verdict, values


def test_every_make_target_named_exists() -> None:
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
    targets = set(re.findall(r"^([a-z][a-z0-9-]*):", makefile, flags=re.MULTILINE))
    named = set(re.findall(r"\bmake ([a-z][a-z0-9-]*(?: [a-z][a-z0-9-]*)*)", _readme()))
    words = {word for phrase in named for word in phrase.split() if "-" in word or word in targets}
    assert words, "README names make targets"
    assert words <= targets, sorted(words - targets)
    for target in re.findall(r"`([a-z][a-z0-9-]+)`", _readme()):
        if target.startswith(("docker-", "provision-", "pull-", "test-")):
            assert target in targets, target


def _slugs(markdown: str) -> set[str]:
    """GitHub's heading anchors: lower case, punctuation dropped, each space a hyphen."""
    return {
        re.sub(r"[^a-z0-9 -]", "", h.lower()).replace(" ", "-")
        for h in re.findall(r"^#{1,6} (.+)$", markdown, flags=re.MULTILINE)
    }


def test_every_relative_link_and_anchor_resolves() -> None:
    text = _readme()
    linked_elsewhere = 0
    for target in re.findall(r"\]\(([^)]+)\)", text):
        if target.startswith(("http://", "https://")):
            continue
        path, _, anchor = target.partition("#")
        if not path:
            assert anchor in _slugs(text), target
            continue
        assert (ROOT / path).exists(), target
        if anchor:  # a section of another Markdown file, such as the decision log
            assert anchor in _slugs((ROOT / path).read_text(encoding="utf-8")), target
            linked_elsewhere += 1
    assert linked_elsewhere >= 10, linked_elsewhere  # the stack table and the design decisions
    for path in re.findall(r"`((?:docs|tests|ui|config|ollama|docker|eval)/[^`\s:]+)`", text):
        assert (ROOT / path).exists(), path  # an image reference has a tag (":"): not a path


def test_the_models_and_retrieval_are_the_configured_defaults() -> None:
    text = _readme()
    modelfile = (ROOT / "ollama" / "Modelfile").read_text(encoding="utf-8")
    base = re.search(r"^FROM (\S+)$", modelfile, flags=re.MULTILINE)
    num_ctx = re.search(r"^PARAMETER num_ctx (\d+)$", modelfile, flags=re.MULTILINE)
    assert base is not None
    assert num_ctx is not None
    assert f"`{base.group(1)}`" in text
    assert f"{int(num_ctx.group(1)):,}-token context" in text
    assert f"`{config.CODE_DERIVED_MODEL}`" in text
    assert f"`{config.DEFAULT_EMBEDDING_MODEL}`" in text
    assert config.DEFAULT_RETRIEVAL_MODE == "vector"
    assert f"vector retrieval, {config.DEFAULT_RERANK_TOP_N} snippets" in text
    assert (
        f"{config.DEFAULT_RETRIEVE_TOP_K} snippets" not in text
    )  # the candidate pool, never served
    assert "30b" not in text.lower().replace("not a 30b one", "")
    named = set(re.findall(r"qwen[\w.:-]*\w", text))
    assert named == {base.group(1), config.CODE_DERIVED_MODEL}, sorted(named)  # no other model


def test_the_diagram_shows_what_runs_and_marks_it_local() -> None:
    diagram = _mermaid(_readme())
    for needed in (
        "nothing leaves it at run time",
        "no route out",
        "mounted read-only",
        "127.0.0.1:8501",
        f"top {config.DEFAULT_RERANK_TOP_N} snippets",
        config.CODE_DERIVED_MODEL,
        config.DEFAULT_EMBEDDING_MODEL,
    ):
        assert needed in diagram, needed
    for absent in ("bm25", "hybrid", "rerank", "8000", "11434"):  # off, or never published
        assert absent not in diagram.lower(), absent


def test_the_architecture_image_is_the_checked_one_and_the_mermaid_stays() -> None:
    data = ARCHITECTURE.read_bytes()
    assert data.startswith(b"\x89PNG\r\n\x1a\n")
    assert len(data) <= 1024 * 1024
    width, height = int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")
    assert (width, height) == (1800, 1000)
    assert hashlib.sha256(data).hexdigest() == ARCHITECTURE_SHA256
    section = _section(_readme(), "## Architecture")
    image = section.index("](docs/images/architecture.png)")
    folded = section.index("<details>")
    assert image < folded < section.index("```mermaid") < section.index("</details>")
    assert "the source the tests check" in section
    _mermaid(_readme())  # exactly one Mermaid block: DoD 2


def test_the_evaluation_table_and_verdict_come_from_the_report() -> None:
    verdict, baseline = _ragas_baseline()
    section = _section(_readme(), "## Results")
    assert f"`{verdict}`" in section
    for metric in METRICS:
        row = re.search(rf"^\| {metric} \|.*\| (\S+ \(\d+/\d+\)) \|$", section, flags=re.MULTILINE)
        assert row is not None, metric
        assert row.group(1) == baseline[metric], metric
    assert "18 hand-written questions" in section
    assert "self-evaluation" in section
    assert "not adopted" in section


def test_the_docker_requirements_match_the_preparation_and_compose() -> None:
    text = _readme()
    script = (ROOT / "docker" / "prepare.sh").read_text(encoding="utf-8")
    compose = (ROOT / "compose.yaml").read_text(encoding="utf-8")
    engine = re.search(r"^MIN_ENGINE=(\S+)$", script, flags=re.MULTILINE)
    compose_min = re.search(r"^MIN_COMPOSE=(\d+\.\d+)\.0$", script, flags=re.MULTILINE)
    assert engine is not None
    assert compose_min is not None
    assert f"Docker Engine {engine.group(1)} or later" in text
    assert f"Compose {compose_min.group(1)} or later" in text
    assert '"$ram_kib" -lt 12000000' in script.replace("${ram_kib:-0}", "$ram_kib")
    assert '"$free_kib" -lt 25000000' in script
    assert "About 12 GB of RAM and 25 GB of free disk" in text
    assert "ollama/ollama:0.34.0@sha256:" in compose
    assert "`ollama/ollama:0.34.0` image" in text
    assert '"127.0.0.1:8501:8501"' in compose
    assert "GPU (NVIDIA): not tested" in compose
    running = " ".join(text.split())
    assert "GPU (a commented block in `compose.yaml`) and arm64 are not tested" in running


def test_measured_figures_are_in_section_22() -> None:
    text = _readme()
    section = _decisions_22()
    figures = (
        "3.7 GB",
        "4.96 GB",
        "about 325 MB",
        "about 14 minutes",
        "1 to 3 minutes",
        "4 min 36 s",
        "45 min 18 s",
        "30 min 10 s",
        "4,315 chunks",
        "about 9.0 GB",
    )
    for figure in figures:
        assert figure in text, figure
        assert figure in section, figure


def test_each_preparation_time_names_the_size_it_was_measured_on() -> None:
    """The key test (22.2): "about 14 minutes" was measured on five files and did not say so."""
    rows = [line for line in _readme().splitlines() if line.startswith("| First preparation")]
    assert len(rows) == 2, rows
    by_time = {row.split(" | ")[-1]: row for row in rows}
    assert "five-file repository" in by_time["about 14 minutes |"]
    assert "synthetic five-file repository" in _decisions_22()
    assert "clone of this project (4,315 chunks" in next(r for r in rows if "45 min 18 s" in r)


def test_the_shared_compose_project_is_explained() -> None:
    """The key test (22.2): a second clone shares the fixed project name and its volumes."""
    text = " ".join(_readme().split())
    compose = (ROOT / "compose.yaml").read_text(encoding="utf-8")
    assert re.search(r"^name: local-code-rag$", compose, flags=re.MULTILINE)
    assert re.search(r"^volumes:\n  models: \{\}\n  index: \{\}$", compose, flags=re.MULTILINE)
    assert "Every clone uses the same Compose project, `local-code-rag`" in text
    assert "a second clone reuses the downloaded models" in text
    assert "replaces the index the other one prepared" in text
    build = (ROOT / "src" / "indexing" / "build_index.py").read_text(encoding="utf-8")
    assert "discard the previous generation" in build


def test_the_privacy_claims_are_exactly_the_tested_ones() -> None:
    text = _readme()
    privacy = _section(text, "## Privacy, and how it is proven")
    assert "The UI container does have a route out" in privacy
    assert not re.search(r"no container (can|could|has|may)", text, flags=re.IGNORECASE)
    for evidence in ("tests/test_docker_compose.py", "ui/launcher.py", "section 22"):
        assert evidence in privacy, evidence
    for claim in ("`internal: true`", "read-only", "`127.0.0.1:8501`", "zero"):
        assert claim in privacy, claim
    compose = (ROOT / "compose.yaml").read_text(encoding="utf-8")
    assert "internal: true" in compose


def test_every_build_is_said_to_contact_the_registries() -> None:
    # B8 (docs/decisions.md, 22.1 and 22.3): even a fully cached build reached the registries.
    text = " ".join(_readme().split())
    for claim in (
        "every run also connects to the image registries while it builds, even with everything"
        " cached",
        "`docker compose up` never builds or pulls",
        "every Docker build also connects to the image registries",
        "every run connects to the image registries while it builds",
    ):
        assert claim in text, claim
    for overclaim in ("(`make docker-prepare`, once)", "the first `test-docker` use the network"):
        assert overclaim not in text, overclaim
    guide = " ".join((ROOT / "docs" / "phase8_owner_guide.md").read_text(encoding="utf-8").split())
    assert "on every run, even when everything is cached" in guide
    decisions = (ROOT / "docs" / "decisions.md").read_text(encoding="utf-8")
    assert "No contact with Docker Hub or ghcr.io was seen" not in decisions
    assert "1 s, but not offline." in decisions


def test_the_demo_gif_is_small_or_still_a_todo() -> None:
    text = _readme()
    if GIF.exists():
        assert GIF.stat().st_size <= GIF_LIMIT
        assert "](docs/demo.gif)" in text
    else:
        assert "<!-- TODO(user): docs/demo.gif, at most 5 MB" in text
        assert "](docs/demo.gif)" not in text  # no broken image


@pytest.mark.parametrize(
    ("heading", "todo"), [("## Why this project", "F8-T1"), ("## What I learned", "F8-T2")]
)
def test_the_owners_sections_exist_and_are_marked_until_written(heading: str, todo: str) -> None:
    section = _section(_readme(), heading).strip()
    assert section, heading
    if "TODO(user)" in section:
        assert todo in section


def test_the_decision_logs_motivation_question_points_to_the_owners_answer() -> None:
    """Section 1 asked it in Phase 0; F8-T1 answered it in the README, and the log links there."""
    decisions = (ROOT / "docs" / "decisions.md").read_text(encoding="utf-8")
    use_case = _section(decisions, "## 1. Use case")
    assert "motivated this assistant" in use_case
    assert "TODO(user): Which concrete situation motivated" not in use_case
    link = '[the README, "Why this project"](../README.md#why-this-project)'
    assert link in use_case
    assert "why-this-project" in _slugs(_readme())
    answer = _section(_readme(), "## Why this project").strip()
    assert answer, "the README's motivation"
    assert "TODO(user)" not in answer


def test_the_learnings_claim_only_what_section_16_records() -> None:
    """F8-T2 as corrected at Gate 2: the modes regressed on dev; the holdout was never spent."""
    learned = " ".join(_section(_readme(), "## What I learned").split())
    post = " ".join((ROOT / "docs" / "post_draft.md").read_text(encoding="utf-8").split())
    decisions = " ".join((ROOT / "docs" / "decisions.md").read_text(encoding="utf-8").split())
    if "TODO(user)" not in learned:
        assert "regressions on the development queries" in learned
    for document in (learned, post):
        assert "held-out" not in document.lower()
    assert "The holdout stays unspent" in decisions


def test_the_capture_expects_the_hosts_multicast_and_nothing_else() -> None:
    guide = " ".join((ROOT / "docs" / "phase8_owner_guide.md").read_text(encoding="utf-8").split())
    expected = guide[guide.index("**Expected:**") : guide.index("The capture sees")]
    for allowed in ("`1.1.1.1.443`", "`224.0.0.251.5353`", "`239.255.255.250.3702`"):
        assert allowed in expected, allowed
    assert "not from a container" in expected
    assert "Any other destination is a finding: stop" in expected


def test_the_quick_start_says_what_the_script_does() -> None:
    """The findings of H28 (22.2): steps, .env, the refused directory, later runs."""
    text = " ".join(_readme().split())
    script = (ROOT / "docker" / "prepare.sh").read_text(encoding="utf-8")
    numbers: set[int] = set()
    shared: list[tuple[str, str]] = []
    for first, last in re.findall(r'say "step (\d+)(?:-(\d+))?:', script):
        numbers.update(range(int(first), int(last or first) + 1))
        if last:
            shared.append((first, last))
    assert numbers == set(range(1, 10))
    assert "numbers its progress lines by step, from 1 to 9" in text
    assert shared == [("6", "7")]  # the key test (22.2): one line for two steps, and it says so
    assert "(steps 6 and 7, mounting and checking, share one line)" in text
    assert "prints nine numbered steps" not in text
    block = script.split('tmp="$ENV_FILE.tmp.$$"', 1)[1].split('} >"$tmp"', 1)[0]
    assert block.count("say ") == 2
    assert "two lines to `.env`: a comment and the path of your repository" in text
    assert "one line to `.env`" not in text
    assert "is this project's own directory" in script
    assert "the script refuses this project's own directory" in text
    assert "| Later preparations, `docker compose up` | seconds |" not in text
    assert "seconds if nothing changed" in text


def test_the_start_up_warning_the_sidebar_and_the_chat_are_explained() -> None:
    text = " ".join(_readme().split())
    docs_ui = (ROOT / "src" / "api" / "docs_ui.py").read_text(encoding="utf-8")
    dockerfile = (ROOT / "docker" / "Dockerfile").read_text(encoding="utf-8")
    assert "`api.docs_unavailable`" in text
    assert '"api.docs_unavailable"' in docs_ui
    assert "/docs answers 404" in dockerfile
    schemas = (ROOT / "src" / "api" / "schemas.py").read_text(encoding="utf-8")
    app = (ROOT / "ui" / "app.py").read_text(encoding="utf-8")
    assert "**Code language**" in text
    assert '"Code language"' in app
    assert "Only snippets of this code language label (not the answer's language)" in schemas
    assert "It does not choose the language of the answer" in text
    limits = " ".join(_section(_readme(), "## Known limits and next steps").split())
    render = (ROOT / "ui" / "chat_render.py").read_text(encoding="utf-8")
    assert "Each question is answered on its own" in limits
    assert "Each question is answered on its own" in render


def test_phase_8_is_closed_only_with_every_item_done_and_the_key_test_noted() -> None:
    section = _decisions_22()
    dod = section.split("**22.7 Definition of Done**", 1)[1].split("**22.8", 1)[0]
    rows = re.findall(r"^\| (\d) \| .+? \| ([^|]+) \|", dod, flags=re.MULTILINE)
    assert [number for number, _ in rows] == [str(n) for n in range(1, 8)]
    assert all(status.strip().startswith("✔") for _, status in rows), rows
    assert "⏳" not in dod
    key_test = dod.split("\n| 7 |", 1)[1]
    notes = ("F8-T3", "the reviewer's own", "an AI agent for the timing", "(H28) did not count")
    for note in notes:
        assert note in key_test, note
    assert "**Status: Phase 8 closed** (2026-12-13)" in section
    dates = (ROOT / "docs" / "decisions.md").read_text(encoding="utf-8").split("\n## ", 1)[0]
    assert "Phase 8 closed: all seven Definition of Done items ✔ (22.7)" in dates


def _locked(package: str) -> str:
    lock = (ROOT / "uv.lock").read_text(encoding="utf-8")
    pattern = rf'^\[\[package\]\]\nname = "{re.escape(package)}"\nversion = "([^"]+)"$'
    found = re.search(pattern, lock, flags=re.MULTILINE)
    assert found is not None, package
    return found.group(1)


def test_the_badges_are_static_and_state_what_the_files_say() -> None:
    badges = re.findall(r"\[!\[([^\]]+)\]\((https://[^)]+)\)\]\(([^)]+)\)", _readme())
    assert [alt for alt, _, _ in badges] == [
        "Python 3.11",
        "Ollama 0.34.0",
        "Docker Compose",
        "CPU only",
        "License: MIT",
    ]
    for _, image, _ in badges:  # static: no service is asked anything about this repository
        assert image.startswith("https://img.shields.io/badge/"), image
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'requires-python = ">=3.11"' in pyproject
    assert "FROM python:3.11-slim@sha256:" in (ROOT / "docker" / "Dockerfile").read_text("utf-8")
    compose = (ROOT / "compose.yaml").read_text(encoding="utf-8")
    assert "ollama/ollama:0.34.0@sha256:" in compose
    assert "GPU (NVIDIA): not tested" in compose
    assert (ROOT / "LICENSE").read_text(encoding="utf-8").startswith("MIT License")


def test_the_clone_command_names_this_repository() -> None:
    text = _readme()
    url = "https://github.com/adrianmarchramon/local-code-rag.git"
    assert f"git clone {url} && cd local-code-rag" in text
    assert "<this repository>" not in text


def test_the_post_links_the_repository_the_readme_clones() -> None:
    """Added after the push (2026-12-14): the post's link is the README's clone URL, no `.git`."""
    post = (ROOT / "docs" / "post_draft.md").read_text(encoding="utf-8")
    clone = re.search(r"git clone (https://github\.com/\S+)\.git && cd ", _readme())
    assert clone, "the README's clone command"
    links = re.findall(r"https://github\.com/\S+", post)
    assert links == [clone.group(1)], links
    assert "the link to the repository" not in post  # the TODO(user) it replaced


def test_the_stack_table_has_the_locked_versions_and_the_right_phases() -> None:
    text = _readme()
    stack = text.split("### The stack, and the phase each piece entered", 1)[1]
    stack = stack.split("\n---\n", 1)[0]
    named = {
        "tree-sitter": "tree-sitter",
        "tree-sitter-python": "tree-sitter-python",
        "ChromaDB": "chromadb",
        "`ollama`": "ollama",
        "FastAPI": "fastapi",
        "Uvicorn": "uvicorn",
        "Streamlit": "streamlit",
        "RAGAS": "ragas",
    }
    for label, package in named.items():
        assert f"{label} {_locked(package)}" in stack, label
    assert len(re.findall(r"\b\d+\.\d+\.\d+\b", stack)) == len(named) + 1  # + Ollama, in compose
    phases = re.findall(r"\| \[(\d)\]\(docs/decisions\.md#(\d+)-([a-z0-9-]+)\) \|$", stack, re.M)
    assert sorted({int(phase) for phase, _, _ in phases}) == list(range(9))
    for phase, section, slug in phases:
        if phase == "0":
            assert int(section) <= 6, section  # sections 1 to 6 are Phase 0's
        else:
            assert slug.startswith(f"phase-{phase}--"), slug


def test_the_evidence_and_the_design_figures_are_recorded() -> None:
    text = " ".join(_readme().split())
    raw = (ROOT / "docs" / "decisions.md").read_text(encoding="utf-8")
    decisions = " ".join(raw.split())
    plan = " ".join((ROOT / "docs" / "phase8_plan.md").read_text(encoding="utf-8").split())
    pairs = (
        ("packets inside the project's networks 4,252", "4,252 packets inside the project"),
        (
            "packets from the stack's containers outside 0",
            "0 packets from the stack's containers to an address outside the project",
        ),
        ("1.1.1.1:443 8, plus 4 to the control container", "8 to `1.1.1.1.443` and 4 to the"),
        ("45 + 48, from the host's own bridge address", "45 to `224.0.0.251.5353` (mDNS) and 48"),
        ("loopback only; the stack adds 127.0.0.1:8501", "the stack adds only `127.0.0.1:8501`"),
        ("`ef_search` to max(1024, vectors), loading refuses less", "to max(1024, vectors);<br>"),
        ("the top 20 equals an exact nearest-neighbour search", "HNSW top-20 equals exact kNN"),
        ("8 DNS queries, and the launcher none", "8 DNS queries; the launcher, none"),
        ("six hostile environments made the API and every CLI exit", "Six minimal cases"),
        ("8 of 9 code answers parsed, but 1 of 9 was judged correct", "8/9 code answers parse"),
        ("identical after one load and after five", "identical after one load and after five"),
        ("the comparison of retrieval modes rests on the development", "The holdout stays unspent"),
    )
    for claim, source in pairs:
        assert claim in text, claim
        assert source in decisions, source
    assert "but the owner judged 1/9 correct" in decisions
    assert "but external DNS still resolved, so it was not adopted" in text
    assert "loopback works and TCP egress fails, but external DNS still resolves" in plan
    sections = re.findall(r"^## \d+\. ", raw, flags=re.MULTILINE)
    assert f"{len(sections)} numbered sections" in text


def test_the_phase_table_matches_the_decision_logs_dates() -> None:
    dates = (ROOT / "docs" / "decisions.md").read_text(encoding="utf-8").split("\n## ", 1)[0]
    ends: dict[str, str] = {}
    for date, phase in re.findall(r"^\| (2026-[\d/-]+) \| (\d): ", dates, flags=re.MULTILINE):
        first, _, last = date.partition("/")
        ends[phase] = first[: len(first) - len(last)] + last if last else first
    phases = _section(_readme(), "## Phases")
    rows = re.findall(r"^\| (\d) \| [^|]+ \| (2026-\d\d-\d\d)", phases, flags=re.MULTILINE)
    assert [number for number, _ in rows] == [str(n) for n in range(9)]
    for number, done in rows:
        assert done == ends[number], number
    assert "2026-12-01, by the owner's amendment of its key test" in phases
    assert "Phase 4 closed by the owner's amendment of DoD 6" in dates


def test_the_layout_names_only_paths_that_exist() -> None:
    block = _readme().split("\n## Repository layout\n", 1)[1].split("```", 2)[1]
    paths = [line.split()[0] for line in block.splitlines() if line.strip()]
    assert len(paths) == 17, paths
    for path in paths:
        assert (ROOT / path).exists(), path
    assert "/project_context/" in (ROOT / "config" / "ingest.ignore").read_text(encoding="utf-8")


def test_no_hosted_ci_is_claimed_while_there_is_none() -> None:
    limits = " ".join(_section(_readme(), "## Known limits and next steps").split())
    assert "**No hosted CI.**" in limits
    assert not (ROOT / ".github").exists()  # with a workflow, this limit and the badges change


def test_the_licence_is_mit_and_no_absolute_path_is_named() -> None:
    assert (ROOT / "LICENSE").read_text(encoding="utf-8").startswith("MIT License")
    text = _readme()
    assert "[MIT](LICENSE)" in text
    assert "/home/" not in text


def test_the_post_draft_and_the_video_script_claim_no_more_than_the_readme() -> None:
    text = " ".join(_readme().split())  # wrapped lines compared as running text
    post = " ".join((ROOT / "docs" / "post_draft.md").read_text(encoding="utf-8").split())
    script = " ".join((ROOT / "docs" / "video_script.md").read_text(encoding="utf-8").split())
    verdict, _ = _ragas_baseline()
    for shared in (f"`{verdict}`", "1 to 3 minutes", "127.0.0.1"):
        assert shared in post, shared
    assert "1 to 3 minutes" in text
    assert "18 questions" in post
    assert "18 hand-written questions" in text
    for document in (post, script):
        assert not re.search(r"no container (can|could|has|may)", document, flags=re.IGNORECASE)
        assert "/home/" not in document
        assert "30b" not in document.lower()
    assert f"at most {GIF_LIMIT // (1024 * 1024)} MB" in script
    readme = _readme()
    for heading, todo in (("## Why this project", "F8-T1"), ("## What I learned", "F8-T2")):
        words = " ".join(_section(readme, heading).split())
        assert (todo in post) if "TODO(user)" in words else (words in post), heading
    assert "every build also checks in with the image registries" in post  # B8, 22.3
    assert "Downloads happen once" not in post
    guide = (ROOT / "docs" / "phase8_owner_guide.md").read_text(encoding="utf-8")
    assert "F8-T3" in guide
    key_test = " ".join(
        guide.split("## 5. The key test (DoD 7)", 1)[1].split("## 6.", 1)[0].split()
    )
    assert "A person who has not seen the project" in key_test  # the owner, 2026-12-13
    assert "Not an AI agent" in key_test
    assert "never this project's directory" in key_test  # H28
    assert "TODO(user)" not in key_test  # F8-T3, given after the key test (22.7)
    assert "F8-T3: an anonymous professional in the field" in key_test
    assert "Time it with a stopwatch, not with an agent that sees the screen" in key_test
    clean_clone = " ".join(
        guide.split("## 1. From a clean clone", 1)[1].split("## 2.", 1)[0].split()
    )
    assert "not the clone itself" in clean_clone  # H28: the guard refuses it
    assert "down -v" not in guide.replace("(`docker compose down`, no `-v`)", "")

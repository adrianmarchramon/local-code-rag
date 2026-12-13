"""Phase 8, B6: every claim and figure in ``README.md`` is tied to its source (G6).

Sources: ``src/config.py``, ``ollama/Modelfile``, ``compose.yaml``, ``docker/prepare.sh``, the
``Makefile``, ``LICENSE``, section 22 of ``docs/decisions.md`` (the Phase 8 measurements) and,
from ``eval/ragas_report.md``, only its verdict line and its "The four metrics" section, read by
a parser that never looks past them. Failure messages name metrics and files, never content
from ``eval/``.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Final

import pytest

from src import config

ROOT: Final = Path(__file__).resolve().parents[1]
README: Final = ROOT / "README.md"
GIF: Final = ROOT / "docs" / "demo.gif"
GIF_LIMIT: Final = 5 * 1024 * 1024
METRICS: Final = ("context_precision", "context_recall", "faithfulness", "answer_relevancy")


def _readme() -> str:
    return README.read_text(encoding="utf-8")


def _section(text: str, heading: str) -> str:
    start = text.index(f"\n{heading}\n") + len(heading) + 2
    level = heading.split(" ", 1)[0]
    following = re.search(rf"^{level} ", text[start:], flags=re.MULTILINE)
    return text[start : start + following.start()] if following else text[start:]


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


def test_every_relative_link_and_anchor_resolves() -> None:
    text = _readme()
    headings = {
        re.sub(r"[^a-z0-9 -]", "", h.lower()).replace(" ", "-")
        for h in re.findall(r"^#{2,3} (.+)$", text, flags=re.MULTILINE)
    }
    for target in re.findall(r"\]\(([^)]+)\)", text):
        if target.startswith(("http://", "https://")):
            continue
        if target.startswith("#"):
            assert target[1:] in headings, target
        else:
            assert (ROOT / target).exists(), target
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


def test_the_evaluation_table_and_verdict_come_from_the_report() -> None:
    verdict, baseline = _ragas_baseline()
    section = _section(_readme(), "## Evaluation")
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
    assert "GPU (a commented block in `compose.yaml`) and arm64 are not\n  tested" in text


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
    )
    for figure in figures:
        assert figure in text, figure
        assert figure in section, figure


def test_the_privacy_claims_are_exactly_the_tested_ones() -> None:
    text = _readme()
    privacy = _section(text, "## Privacy")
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


@pytest.mark.parametrize(("heading", "todo"), [("## Why", "F8-T1"), ("## What I learned", "F8-T2")])
def test_the_owners_sections_exist_and_are_marked_until_written(heading: str, todo: str) -> None:
    section = _section(_readme(), heading).strip()
    assert section, heading
    if "TODO(user)" in section:
        assert todo in section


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
    for first, last in re.findall(r'say "step (\d+)(?:-(\d+))?:', script):
        numbers.update(range(int(first), int(last or first) + 1))
    assert numbers == set(range(1, 10))
    assert "prints nine numbered steps" in text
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
    limits = " ".join(_section(_readme(), "## Limits").split())
    render = (ROOT / "ui" / "chat_render.py").read_text(encoding="utf-8")
    assert "Each question is answered on its own" in limits
    assert "Each question is answered on its own" in render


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
    for heading, todo in (("## Why", "F8-T1"), ("## What I learned", "F8-T2")):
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
    clean_clone = " ".join(
        guide.split("## 1. From a clean clone", 1)[1].split("## 2.", 1)[0].split()
    )
    assert "not the clone itself" in clean_clone  # H28: the guard refuses it
    assert "down -v" not in guide.replace("(`docker compose down`, no `-v`)", "")

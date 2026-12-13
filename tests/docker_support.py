"""Phase 8: typed helpers for the Docker tests (``make test-docker``) and their static twins.

* :func:`dockerfile_stages` parses ``docker/Dockerfile`` into stages and instructions (enough for
  the static rules: line continuations and comments, no variable expansion);
* :func:`expected_packages` is the set of distributions ``uv sync`` installs for a group on
  Linux x86_64 with Python 3.11, from ``uv export`` with the markers evaluated (H2);
* :func:`docker` runs the Docker CLI, and :func:`image_layers` lists every layer of an image
  from ``docker save`` (paths, owners and modes; never file contents).
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

ROOT: Final = Path(__file__).resolve().parents[1]
DOCKERFILE: Final = ROOT / "docker" / "Dockerfile"
DOCKERIGNORE: Final = ROOT / ".dockerignore"
LINUX_311: Final = {
    "python_version": "3.11",
    "python_full_version": "3.11.14",
    "sys_platform": "linux",
    "platform_system": "Linux",
    "platform_machine": "x86_64",
    "os_name": "posix",
    "implementation_name": "cpython",
    "platform_python_implementation": "CPython",
    "extra": "",
}
GROUP_SELECTIONS: Final = {
    "api": ("--no-default-groups", "--group", "api"),
    "ui": ("--only-group", "ui"),
}


@dataclass(frozen=True, slots=True)
class Instruction:
    keyword: str  # upper case
    args: str  # the rest of the logical line, continuations joined with a space


@dataclass(frozen=True, slots=True)
class Stage:
    base: str  # what FROM names: an image reference or an earlier stage
    name: str | None
    instructions: tuple[Instruction, ...]


def dockerfile_lines(text: str) -> list[str]:
    """Logical lines: comments and blank lines dropped, ``\\`` continuations joined."""
    logical: list[str] = []
    pending = ""
    for raw in text.splitlines():
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.endswith("\\"):
            pending += stripped[:-1].strip() + " "
            continue
        logical.append(pending + stripped)
        pending = ""
    assert not pending, "a continuation runs past the end of the Dockerfile"
    return logical


def dockerfile_stages(text: str) -> list[Stage]:
    stages: list[Stage] = []
    current: tuple[str, str | None] | None = None
    body: list[Instruction] = []
    for line in dockerfile_lines(text):
        keyword, _, args = line.partition(" ")
        keyword = keyword.upper()
        if keyword == "FROM":
            if current is not None:
                stages.append(Stage(current[0], current[1], tuple(body)))
            match = re.fullmatch(r"(\S+)(?:\s+AS\s+(\S+))?", args.strip(), flags=re.IGNORECASE)
            assert match is not None, line
            current, body = (match.group(1), match.group(2)), []
        else:
            assert current is not None, f"{keyword} before the first FROM"
            body.append(Instruction(keyword, args.strip()))
    if current is not None:
        stages.append(Stage(current[0], current[1], tuple(body)))
    return stages


def stage(stages: list[Stage], name: str) -> Stage:
    found = [s for s in stages if s.name == name]
    assert len(found) == 1, f"stage {name!r}: {len(found)} found"
    return found[0]


def lineage(stages: list[Stage], name: str) -> list[str]:
    """The chain of bases from a stage down to its image reference."""
    names = {s.name for s in stages}
    chain = [name]
    while chain[-1] in names:
        chain.append(stage(stages, chain[-1]).base)
    return chain


def dockerignore_patterns() -> list[str]:
    return [
        line.strip()
        for line in DOCKERIGNORE.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]


def _tool(name: str) -> str:
    path = shutil.which(name)
    assert path is not None, f"{name} is required"
    return path


def expected_packages(group: str) -> set[str]:
    """Distributions ``uv sync`` installs for ``group`` on Linux x86_64, Python 3.11."""
    exported = subprocess.run(  # noqa: S603  # the project's uv, constant arguments
        [_tool("uv"), "export", "--frozen", "--offline", "--no-hashes", "--no-header",
         "--no-annotate", "--no-emit-project", "--format", "requirements-txt",
         *GROUP_SELECTIONS[group]],
        cwd=ROOT, capture_output=True, text=True, check=True,
    ).stdout  # fmt: skip
    names: set[str] = set()
    for line in exported.splitlines():
        line = line.strip()
        if not line or line.startswith(("#", "-")):
            continue
        requirement = Requirement(line)
        if requirement.marker is None or requirement.marker.evaluate(LINUX_311):
            names.add(canonicalize_name(requirement.name))
    return names


def docker(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603  # the Docker CLI with arguments built by the tests
        [_tool("docker"), *args], capture_output=True, text=True, check=check
    )


@dataclass(frozen=True, slots=True)
class Entry:
    path: str  # without a leading "./" or "/"
    uid: int
    mode: int
    is_dir: bool


def _relative(name: str) -> str:
    return name.removeprefix("./").lstrip("/")


def image_layers(image: str, workdir: Path) -> list[list[Entry]]:
    """Every layer of ``image`` (``docker save``), in order: paths, owners and modes only."""
    archive = workdir / "image.tar"
    docker("save", "--output", str(archive), image)
    layers: list[list[Entry]] = []
    with tarfile.open(archive) as outer:
        manifest_member = outer.extractfile("manifest.json")
        assert manifest_member is not None
        manifest = json.loads(manifest_member.read())
        assert len(manifest) == 1
        for name in manifest[0]["Layers"]:
            blob = outer.extractfile(name)
            assert blob is not None, name
            with tarfile.open(fileobj=blob, mode="r|*") as layer:
                layers.append([Entry(_relative(m.name), m.uid, m.mode, m.isdir()) for m in layer])
    archive.unlink()
    return layers


def installed_distributions(entries: list[Entry], venv: str = "opt/venv") -> set[str]:
    pattern = re.compile(rf"{re.escape(venv)}/lib/python3\.11/site-packages/([^/]+)\.dist-info/")
    names: set[str] = set()
    for entry in entries:
        match = pattern.match(entry.path)
        if match:
            names.add(canonicalize_name(match.group(1).rsplit("-", 1)[0]))
    return names

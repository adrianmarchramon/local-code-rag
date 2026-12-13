"""Phase 8: ``compose.yaml`` and its overrides as typed data, for the static tests.

The files are read with PyYAML's safe loader (PyYAML is already in ``uv.lock``; no new
dependency). Anchors and merge keys (``<<: *hardened``) are resolved by the loader. Everything
untyped stays inside this module: the tests only see the dataclasses below.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Final, cast

import yaml  # type: ignore[import-untyped]  # PyYAML ships no stubs; typed below

ROOT: Final = Path(__file__).resolve().parents[1]
COMPOSE: Final = ROOT / "compose.yaml"
BUILD_OVERRIDE: Final = ROOT / "docker" / "compose.build.yml"
PROVISION_OVERRIDE: Final = ROOT / "docker" / "compose.provision.yml"
PREPARE_SCRIPT: Final = ROOT / "docker" / "prepare.sh"


@dataclass(frozen=True, slots=True)
class Mount:
    type: str
    source: str
    target: str
    read_only: bool
    create_host_path: bool | None


@dataclass(frozen=True, slots=True)
class Service:
    name: str
    keys: frozenset[str]
    image: str | None
    pull_policy: str | None
    environment: dict[str, str]
    ports: tuple[str, ...]
    networks: tuple[str, ...]
    mounts: tuple[Mount, ...]
    read_only: bool
    tmpfs: tuple[str, ...]
    cap_drop: tuple[str, ...]
    security_opt: tuple[str, ...]
    restart: str | None
    healthcheck: tuple[str, ...]
    depends_on: dict[str, str]
    build: dict[str, str]


@dataclass(frozen=True, slots=True)
class ComposeFile:
    text: str
    name: str | None
    keys: frozenset[str]
    services: dict[str, Service]
    networks: dict[str, dict[str, object]]
    volumes: frozenset[str]


def _mapping(value: object, where: str) -> dict[str, object]:
    if value is None:
        return {}
    assert isinstance(value, dict), f"{where}: expected a mapping"
    return {str(k): v for k, v in value.items()}


def _strings(value: object, where: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, dict):
        return tuple(str(k) for k in value)
    assert isinstance(value, list), f"{where}: expected a list"
    return tuple(str(v) for v in value)


def _mount(value: object, where: str) -> Mount:
    raw = _mapping(value, where)  # the project only uses the long syntax
    bind = _mapping(raw.get("bind"), f"{where}.bind")
    create = bind.get("create_host_path")
    return Mount(
        type=str(raw["type"]),
        source=str(raw["source"]),
        target=str(raw["target"]),
        read_only=bool(raw.get("read_only", False)),
        create_host_path=None if create is None else bool(create),
    )


def _service(name: str, value: object) -> Service:
    raw = _mapping(value, name)
    health = _mapping(raw.get("healthcheck"), f"{name}.healthcheck")
    depends = _mapping(raw.get("depends_on"), f"{name}.depends_on")
    return Service(
        name=name,
        keys=frozenset(raw),
        image=None if raw.get("image") is None else str(raw["image"]),
        pull_policy=None if raw.get("pull_policy") is None else str(raw["pull_policy"]),
        environment={k: str(v) for k, v in _mapping(raw.get("environment"), name).items()},
        ports=_strings(raw.get("ports"), f"{name}.ports"),
        networks=_strings(raw.get("networks"), f"{name}.networks"),
        mounts=tuple(
            _mount(v, f"{name}.volumes") for v in cast(list[object], raw.get("volumes") or [])
        ),
        read_only=bool(raw.get("read_only", False)),
        tmpfs=_strings(raw.get("tmpfs"), f"{name}.tmpfs"),
        cap_drop=_strings(raw.get("cap_drop"), f"{name}.cap_drop"),
        security_opt=_strings(raw.get("security_opt"), f"{name}.security_opt"),
        restart=None if raw.get("restart") is None else str(raw["restart"]),
        healthcheck=_strings(health.get("test"), f"{name}.healthcheck.test"),
        depends_on={
            k: str(_mapping(v, f"{name}.depends_on.{k}").get("condition"))
            for k, v in depends.items()
        },
        build={k: str(v) for k, v in _mapping(raw.get("build"), f"{name}.build").items()},
    )


def load(path: Path) -> ComposeFile:
    text = path.read_text(encoding="utf-8")
    raw = _mapping(yaml.safe_load(text), path.name)
    return ComposeFile(
        text=text,
        name=None if raw.get("name") is None else str(raw["name"]),
        keys=frozenset(raw),
        services={k: _service(k, v) for k, v in _mapping(raw.get("services"), "services").items()},
        networks={
            k: _mapping(v, f"networks.{k}")
            for k, v in _mapping(raw.get("networks"), "networks").items()
        },
        volumes=frozenset(_mapping(raw.get("volumes"), "volumes")),
    )

"""Phase 4, Step 4: one metadata filter, identical in the dense and the lexical branch.

A :class:`RetrievalFilter` narrows retrieval by ``language``, an exact ``file_path`` and a
``directory`` *including its subdirectories* (decisions F4-P7, R10). It is resolved once
against the :class:`Catalog` of the loaded nodes into a :class:`ResolvedFilter`, which then
produces both the predicate the BM25 branch applies *before ranking* and the
``MetadataFilters`` the Chroma branch sends (``EQ`` and ``IN``, combined with AND), so the
two branches can never disagree about what a filter means.

Rules:

* Paths are normalized lexically: a leading ``./`` and a trailing ``/`` are dropped;
  absolute paths, ``..`` segments, empty segments and backslashes are usage errors.
* ``directory`` matches by segments: ``src/api`` covers ``src/api`` and ``src/api/v1`` but
  never ``src/api_v2``. Chroma has no prefix operator, so the prefix is expanded to the
  known directories under it and sent as ``$in``; an empty ``$in`` is never sent.
* The root (``""`` or ``.``) does not restrict (owner's Q6). An unknown file or directory is
  a usage error (exit 2); a recognized language without chunks, or known values that no
  chunk satisfies together, resolve to an empty result without querying (owner's Q5).
* Logs name the active filters, never their values (paths can be sensitive).
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Final

from llama_index.core.schema import BaseNode
from llama_index.core.vector_stores import FilterOperator, MetadataFilter, MetadataFilters

from src.errors import InvalidQueryError

ROOT: Final = ""


@dataclass(frozen=True, slots=True)
class RetrievalFilter:
    """What the caller asked for (unvalidated)."""

    language: str | None = None
    file_path: str | None = None
    directory: str | None = None


@dataclass(frozen=True, slots=True)
class Catalog:
    """Per indexed file: its directory and language (from the nodes' metadata)."""

    files: Mapping[str, tuple[str, str]]  # file_path -> (directory, language)

    @classmethod
    def from_nodes(cls, nodes: Iterable[BaseNode]) -> Catalog:
        files: dict[str, tuple[str, str]] = {}
        for node in nodes:
            metadata = node.metadata
            files[str(metadata["file_path"])] = (
                str(metadata["directory"]),
                str(metadata["language"]),
            )
        return cls(files)

    @property
    def directories(self) -> frozenset[str]:
        return frozenset(directory for directory, _ in self.files.values())


def normalize_path(value: str, field: str) -> str:
    """A repository-relative POSIX path with no ``./`` prefix or ``/`` suffix (``""`` = root)."""
    if "\\" in value:
        raise InvalidQueryError(f"{field}: use '/' as the separator, not '\\'.")
    if value.startswith("/"):
        raise InvalidQueryError(f"{field}: must be relative to the repository, not absolute.")
    path = value
    while path.startswith("./"):
        path = path[2:]
    path = path.rstrip("/")
    if path in ("", "."):
        return ROOT
    parts = path.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise InvalidQueryError(f"{field}: '.', '..' and empty segments are not allowed.")
    return path


def _under(directory: str, prefix: str) -> bool:
    return directory == prefix or directory.startswith(prefix + "/")


@dataclass(frozen=True, slots=True)
class ResolvedFilter:
    """A validated filter. ``directories`` is None when the directory does not restrict."""

    language: str | None
    file_path: str | None
    directories: tuple[str, ...] | None
    matches_nothing: bool

    @property
    def active(self) -> tuple[str, ...]:
        """Names of the active filters, for logs (never their values)."""
        names = (
            ("language", self.language is not None),
            ("file_path", self.file_path is not None),
            ("directory", self.directories is not None),
        )
        return tuple(name for name, on in names if on)

    def accepts(self, metadata: Mapping[str, object]) -> bool:
        """The predicate of the lexical branch (applied before ranking)."""
        if self.matches_nothing:
            return False
        if self.language is not None and metadata.get("language") != self.language:
            return False
        if self.file_path is not None and metadata.get("file_path") != self.file_path:
            return False
        return self.directories is None or metadata.get("directory") in self.directories

    def metadata_filters(self) -> MetadataFilters | None:
        """The same filter for Chroma (EQ/IN, AND); None when nothing restricts."""
        filters: list[MetadataFilter | MetadataFilters] = []
        if self.language is not None:
            filters.append(
                MetadataFilter(key="language", value=self.language, operator=FilterOperator.EQ)
            )
        if self.file_path is not None:
            filters.append(
                MetadataFilter(key="file_path", value=self.file_path, operator=FilterOperator.EQ)
            )
        if self.directories is not None:
            if not self.directories:  # pragma: no cover - resolve() never builds one
                raise InvalidQueryError("an empty directory set cannot be sent to the store")
            filters.append(
                MetadataFilter(
                    key="directory", value=list(self.directories), operator=FilterOperator.IN
                )
            )
        return MetadataFilters(filters=filters) if filters else None


NO_FILTER: Final = ResolvedFilter(None, None, None, False)


def resolve(
    requested: RetrievalFilter, catalog: Catalog, known_languages: Collection[str]
) -> ResolvedFilter:
    """Validate ``requested`` against the loaded nodes (see the module docstring)."""
    language = requested.language
    if language is not None and language not in known_languages:
        raise InvalidQueryError(
            f"Unknown language {language!r}; use one of {sorted(known_languages)}."
        )
    file_path = None
    if requested.file_path is not None:
        file_path = normalize_path(requested.file_path, "file_path")
        if file_path == ROOT or file_path not in catalog.files:
            raise InvalidQueryError("file_path is not a file of the index.")
    directories: tuple[str, ...] | None = None
    if requested.directory is not None:
        prefix = normalize_path(requested.directory, "directory")
        if prefix != ROOT:
            directories = tuple(sorted(d for d in catalog.directories if _under(d, prefix)))
            if not directories:
                raise InvalidQueryError("directory is not a directory of the index.")
    candidate = ResolvedFilter(language, file_path, directories, False)
    matches = any(
        candidate.accepts({"file_path": path, "directory": directory, "language": lang})
        for path, (directory, lang) in catalog.files.items()
    )
    return candidate if matches else ResolvedFilter(language, file_path, directories, True)


def with_language(resolved: ResolvedFilter, language: str | None) -> ResolvedFilter:
    """``search(language=…, where=…)``: one filter; conflicting languages are a usage error."""
    if language is None:
        return resolved
    if resolved.language not in (None, language):
        raise InvalidQueryError("language and the filter's language disagree.")
    return ResolvedFilter(
        language, resolved.file_path, resolved.directories, resolved.matches_nothing
    )


def node_ids_accepted(nodes: Sequence[BaseNode], resolved: ResolvedFilter) -> list[str]:
    """Node IDs the predicate keeps, in node order (the lexical branch's candidate set)."""
    return [node.node_id for node in nodes if resolved.accepts(node.metadata)]

"""Phase 4, Step 3: cross-encoder reranking behind a small protocol (decisions F4-P8..P13).

A bi-encoder embeds the query and each chunk apart; a cross-encoder reads them *together*
and scores how well the chunk answers the query, which is slower but much more precise.
So the reranker only sees the short list of candidates (the union of the dense and BM25
branches, at most 40) and keeps the best ``top_n`` (5) for the LLM.

* :class:`Reranker` is the protocol the orchestrator (Step 5) depends on; tests use a fake.
* :class:`OnnxReranker` runs ``BAAI/bge-reranker-base`` (pinned revision) on onnxruntime's
  ``CPUExecutionProvider``, with an injected session and an injected ``tokenizers`` tokenizer.
* :func:`load_reranker` verifies the pinned files (size and sha256) and builds it, importing
  onnxruntime only through :mod:`src.retrieval.ort_loader` (telemetry off first). A missing
  or altered file raises :class:`~src.errors.RerankerUnavailableError` naming
  ``make provision-reranker``; nothing is ever downloaded and there is no silent fallback.

The pair (F4-P13) is the query against ``file_path``, the ``symbol`` line when there is one,
a blank line and the chunk text. The model reads at most 512 tokens per pair: the query is
never cut (a query that does not fit is a usage error), only the document's tail is, and
every truncated pair is counted. Pairs are scored in batches of at most 16 in a
deterministic order; the ranking is by ``(-logit, node_id)``. The public ``score`` is
``sigmoid(logit)`` as a native ``float`` (Phase 5 rounds it and Phase 6 types it as
``float``); the raw logit stays in :class:`Scored`. Query and chunk text never reach logs.

This module does not import LlamaIndex: candidates are plain records, so swapping the
reranker or the vector store does not touch it.
"""

from __future__ import annotations

import hashlib
import logging
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Protocol

import numpy as np
import numpy.typing as npt
from tokenizers import Encoding, Tokenizer

from src.config import (
    RERANK_FILES,
    RERANK_MAX_LENGTH,
    RERANK_MODEL,
    RERANK_REVISION,
    PinnedFile,
)
from src.errors import InvalidQueryError, RerankerInferenceError, RerankerUnavailableError
from src.retrieval.ort_loader import OrtModule, OrtSession, load_onnxruntime

logger = logging.getLogger(__name__)

_COMPONENT: Final = "rerank"
PROVIDERS: Final = ("CPUExecutionProvider",)
PROVISION_HINT: Final = "Provision it with `make provision-reranker` (one-time, verified)."
PAD_TOKEN: Final = "<pad>"  # noqa: S105 (a token name, not a password)
_HASH_CHUNK: Final = 1 << 20


@dataclass(frozen=True, slots=True)
class Candidate:
    """What the reranker needs from a retrieved chunk (no LlamaIndex types)."""

    node_id: str
    file_path: str
    symbol: str | None
    text: str


@dataclass(frozen=True, slots=True)
class Scored:
    node_id: str
    logit: float
    score: float  # sigmoid(logit), in (0, 1)
    truncated: bool


@dataclass(frozen=True, slots=True)
class RerankResult:
    """The top ``top_n`` by ``(-logit, node_id)``, and what it cost (counts, no text)."""

    ranked: tuple[Scored, ...]
    scored: int
    truncated: int
    batches: int
    duration_ms: float


class Reranker(Protocol):
    @property
    def name(self) -> str: ...

    def rerank(self, query: str, candidates: Sequence[Candidate], top_n: int) -> RerankResult: ...


def pair_document(candidate: Candidate) -> str:
    """The document side of the pair: path, the symbol line if any, a blank line, the text."""
    header = (
        candidate.file_path
        if candidate.symbol is None
        else (f"{candidate.file_path}\n{candidate.symbol}")
    )
    return f"{header}\n\n{candidate.text}"


def sigmoid(logit: float) -> float:
    """Numerically stable logistic function, as a native float."""
    if logit >= 0:
        return 1.0 / (1.0 + math.exp(-logit))
    z = math.exp(logit)
    return z / (1.0 + z)


class PairTokenizer(Protocol):
    """The part of ``tokenizers.Tokenizer`` the reranker uses."""

    def encode(
        self, sequence: str, pair: str | None = None, *, add_special_tokens: bool = True
    ) -> Encoding: ...

    def post_process(
        self, encoding: Encoding, pair: Encoding | None = None, add_special_tokens: bool = True
    ) -> Encoding: ...

    def num_special_tokens_to_add(self, is_pair: bool) -> int: ...

    def token_to_id(self, token: str) -> int | None: ...


class OnnxReranker:
    """A cross-encoder on an injected onnxruntime session and tokenizer (see the docstring)."""

    def __init__(
        self,
        session: OrtSession,
        tokenizer: PairTokenizer,
        *,
        max_length: int = RERANK_MAX_LENGTH,
        batch_size: int = 16,
        name: str = f"{RERANK_MODEL}@{RERANK_REVISION[:8]}",
    ) -> None:
        if max_length < 8 or batch_size < 1:
            raise RerankerUnavailableError("max_length must be >= 8 and batch_size >= 1")
        self._inputs = {arg.name for arg in session.get_inputs()}
        if "input_ids" not in self._inputs:
            raise RerankerUnavailableError(
                f"the model does not take input_ids (inputs: {sorted(self._inputs)})"
            )
        pad = tokenizer.token_to_id(PAD_TOKEN)
        if pad is None:
            raise RerankerUnavailableError(f"the tokenizer has no {PAD_TOKEN} token")
        self._session = session
        self._tokenizer = tokenizer
        self._pad = pad
        self._specials = tokenizer.num_special_tokens_to_add(True)
        self._max_length = max_length
        self._batch_size = batch_size
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    def encode_pair(self, query: str, candidate: Candidate) -> tuple[list[int], bool]:
        """Token IDs of the pair, cutting only the document's tail; whether it was cut."""
        encoded_query = self._tokenizer.encode(query, add_special_tokens=False)
        budget = self._max_length - self._specials - len(encoded_query.ids)
        if budget < 1:
            raise InvalidQueryError(
                f"The query takes {len(encoded_query.ids)} reranker tokens: it leaves no room "
                f"for the chunk in {self._max_length}. Shorten it (it is never truncated)."
            )
        document = self._tokenizer.encode(pair_document(candidate), add_special_tokens=False)
        truncated = len(document.ids) > budget
        if truncated:
            document.truncate(budget)
        pair = self._tokenizer.post_process(encoded_query, document, add_special_tokens=True)
        return list(pair.ids), truncated

    def _feed(self, rows: Sequence[Sequence[int]]) -> dict[str, npt.NDArray[np.int64]]:
        width = max(len(row) for row in rows)
        ids = np.full((len(rows), width), self._pad, dtype=np.int64)
        mask = np.zeros((len(rows), width), dtype=np.int64)
        for position, row in enumerate(rows):
            ids[position, : len(row)] = row
            mask[position, : len(row)] = 1
        feed = {"input_ids": ids}
        if "attention_mask" in self._inputs:
            feed["attention_mask"] = mask
        if "token_type_ids" in self._inputs:
            feed["token_type_ids"] = np.zeros_like(ids)
        return feed

    def _logits(self, rows: Sequence[Sequence[int]]) -> list[float]:
        outputs = self._session.run(None, self._feed(rows))
        if not outputs:
            raise RerankerInferenceError("the model returned no output")
        logits = np.asarray(outputs[0], dtype=np.float64)
        if logits.ndim == 2 and logits.shape[1] == 1:
            logits = logits[:, 0]
        if logits.shape != (len(rows),):
            raise RerankerInferenceError(
                f"the model returned logits of shape {logits.shape} for {len(rows)} pairs"
            )
        if not np.all(np.isfinite(logits)):
            raise RerankerInferenceError("the model returned a non-finite logit")
        return [float(value) for value in logits]

    def rerank(self, query: str, candidates: Sequence[Candidate], top_n: int) -> RerankResult:
        """Score every candidate and return the best ``top_n`` (see the module docstring)."""
        if not query.strip():
            raise InvalidQueryError("The query is empty.")
        if type(top_n) is not int or top_n < 1:
            raise InvalidQueryError(f"top_n must be a positive integer, got {top_n!r}.")
        ids = [c.node_id for c in candidates]
        if len(set(ids)) != len(ids):
            raise InvalidQueryError("The candidates repeat a node ID.")
        started = time.perf_counter()
        encoded = []
        for candidate in candidates:
            row, cut = self.encode_pair(query, candidate)
            encoded.append((candidate.node_id, row, cut))
        # Deterministic batches; sorting by length also keeps padding small.
        encoded.sort(key=lambda item: (len(item[1]), item[0]))
        logits: dict[str, float] = {}
        batches = 0
        for start in range(0, len(encoded), self._batch_size):
            batch = encoded[start : start + self._batch_size]
            for (node_id, _, _), logit in zip(
                batch, self._logits([r for _, r, _ in batch]), strict=True
            ):
                logits[node_id] = logit
            batches += 1
        cut_ids = {node_id for node_id, _, cut in encoded if cut}
        ranked = sorted(logits.items(), key=lambda item: (-item[1], item[0]))[:top_n]
        result = RerankResult(
            ranked=tuple(Scored(n, lg, sigmoid(lg), n in cut_ids) for n, lg in ranked),
            scored=len(encoded),
            truncated=len(cut_ids),
            batches=batches,
            duration_ms=round((time.perf_counter() - started) * 1000, 1),
        )
        logger.info(
            "rerank.done",
            extra={
                "component": _COMPONENT,
                "query_length": len(query),
                "candidates": result.scored,
                "truncated_pairs": result.truncated,
                "batches": result.batches,
                "top_n": top_n,
                "duration_ms": result.duration_ms,
            },
        )
        return result


# --- the factory -------------------------------------------------------------------------------


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(_HASH_CHUNK):
            digest.update(block)
    return digest.hexdigest()


def verify_files(model_dir: Path, files: Sequence[PinnedFile] = RERANK_FILES) -> float:
    """Check every pinned file (regular file, size, sha256); return the time it took (ms)."""
    started = time.perf_counter()
    for pinned in files:
        path = model_dir / pinned.path
        if path.is_symlink() or not path.is_file():
            raise RerankerUnavailableError(
                f"The reranker file {pinned.path} is missing from {model_dir}. {PROVISION_HINT}"
            )
        size = path.stat().st_size
        if size != pinned.size:
            raise RerankerUnavailableError(
                f"The reranker file {pinned.path} has {size} B, not the pinned {pinned.size} B. "
                f"{PROVISION_HINT}"
            )
        if _sha256(path) != pinned.sha256:
            raise RerankerUnavailableError(
                f"The reranker file {pinned.path} is not the pinned one (sha256). {PROVISION_HINT}"
            )
    return round((time.perf_counter() - started) * 1000, 1)


def load_reranker(
    model_dir: Path | None = None,
    *,
    batch_size: int | None = None,
    threads: int | None = None,
    files: Sequence[PinnedFile] = RERANK_FILES,
    ort_loader: Callable[[], OrtModule] = load_onnxruntime,
    tokenizer_from_file: Callable[[str], PairTokenizer] = Tokenizer.from_file,
) -> OnnxReranker:
    """Verify the pinned files and build the ONNX reranker (once; never per query)."""
    from src import config

    directory = config.RERANK_MODEL_DIR if model_dir is None else model_dir
    started = time.perf_counter()
    verify_ms = verify_files(directory, files)
    ort = ort_loader()
    options = ort.SessionOptions()
    options.enable_profiling = False
    options.log_severity_level = 3
    if threads is not None:
        options.intra_op_num_threads = threads
    model_path = directory / files[0].path
    try:
        session = ort.InferenceSession(str(model_path), sess_options=options, providers=PROVIDERS)
    except RuntimeError as error:  # onnxruntime's Fail/InvalidGraph derive from RuntimeError
        raise RerankerUnavailableError(
            f"onnxruntime could not load {files[0].path} ({type(error).__name__}). {PROVISION_HINT}"
        ) from error
    tokenizer = tokenizer_from_file(str(directory / files[1].path))
    reranker = OnnxReranker(
        session,
        tokenizer,
        batch_size=config.RERANK_BATCH_SIZE if batch_size is None else batch_size,
    )
    logger.info(
        "rerank.loaded",
        extra={
            "component": _COMPONENT,
            "model": reranker.name,
            "verify_ms": verify_ms,
            "load_ms": round((time.perf_counter() - started) * 1000, 1),
        },
    )
    return reranker

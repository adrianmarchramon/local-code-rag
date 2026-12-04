"""Typed error hierarchy for the local stack: configuration, Ollama access, network policy.

Messages are meant to be actionable: what failed, the likely cause, and the command that
fixes it. Code that translates a lower-level failure chains it with ``raise ... from``.
"""

from __future__ import annotations


class LocalStackError(Exception):
    """Base class for every error raised by this project's local-stack code."""


class ConfigurationError(LocalStackError):
    """A setting is malformed or violates the local-only policy (raised on import)."""


class OllamaUnavailableError(LocalStackError):
    """The Ollama server cannot be reached at the configured address."""


class ModelNotFoundError(LocalStackError):
    """A configured model is not present in the local Ollama model store."""

    def __init__(self, model: str, fix_command: str | None = None) -> None:
        self.model = model
        self.fix_command = fix_command or f"ollama pull {model}"
        super().__init__(
            f"Model {model!r} is not in the local Ollama store. Fix: run `{self.fix_command}`."
        )


class ExternalNetworkAccessError(LocalStackError):
    """A connection or name lookup to a non-loopback destination was blocked."""

    def __init__(self, operation: str, destination: str) -> None:
        self.operation = operation
        self.destination = destination
        super().__init__(
            f"Blocked {operation} to non-loopback destination {destination!r}: this project "
            "must not reach external networks at runtime. If it is a trusted local service "
            "(e.g. the `ollama` container in Docker Compose), add it to LOCAL_ALLOWED_HOSTS."
        )


class VerificationError(LocalStackError):
    """A local inference check ran but produced an invalid result."""


class IngestionError(LocalStackError):
    """Ingestion cannot proceed: invalid filtering rules or an unusable repository."""


class IgnoreRulesError(IngestionError):
    """An ignore source (built-in patterns, corpus rules file, or a corpus ``.gitignore``)
    cannot be read or compiled.

    Fatal on purpose (fail-closed): indexing without the project's ignore rules could
    index exactly what the project meant to hide.
    """


class RepositoryRootError(IngestionError):
    """The repository to ingest does not exist or is not a directory (fatal)."""


class NoDocumentsError(IngestionError):
    """The repository root is valid but nothing in it passed the filters (decision D8).

    Raised by ``load_repository`` so that an empty index is never built silently; the
    function that also returns the load report returns the empty result instead.
    """


class ChunkingError(IngestionError):
    """Chunking cannot proceed, or produced a span that breaks its own contract (a bug)."""


class InvalidChunkingRulesError(ChunkingError):
    """A chunking parameter is invalid, such as a non-positive size cap."""


class ParserUnavailableError(ChunkingError):
    """A grammar registered for a language could not be loaded.

    Grammars ship compiled inside their wheels (decision P1) and are never downloaded, so
    this means the virtual environment does not match ``uv.lock``: run ``make install``.
    """


class InvalidDocumentError(ChunkingError):
    """A document handed to the chunker breaks the loader's contract.

    Node IDs are derived from ``doc_id``, so a document without the loader's six metadata
    keys, with ``doc_id != file_path`` (for example a ``Document`` created without ``id_``,
    which gets a random UUID) or a repeated ``doc_id`` would produce nodes that change from
    run to run. Build documents with ``src.ingestion.loader.load_repository``.
    """


# --- Phase 3: embeddings and the vector index ------------------------------------------------


class EmbeddingRecipeError(ConfigurationError):
    """``EMBEDDING_MODEL`` has no embedding recipe (prefixes, dimension, context).

    Embedding without the model's task prefixes would silently put documents and queries
    in different parts of the vector space, so an unknown model is a configuration error.
    """


class UnverifiedModelError(VerificationError):
    """The local embedding model is not the one its recipe was verified for.

    Raised when the model has no local weights, its digest is not in the recipe's list of
    verified digests, or ``ollama show`` reports another context length or dimension.
    """


class InvalidEmbeddingError(VerificationError):
    """The embedder returned the wrong number of vectors, or an invalid vector."""


class EmbeddingInputTooLongError(VerificationError):
    """An input exceeds the embedding model's context and ``truncate`` is off.

    ``index`` is the input's position in its batch and ``length`` its length in
    characters, when known; the text itself is never part of the error.
    """

    def __init__(self, message: str, *, index: int | None = None, length: int | None = None):
        self.index = index
        self.length = length
        super().__init__(message)


class IndexingError(LocalStackError):
    """Base class for vector-index errors (Phase 3)."""


class VectorStoreError(IndexingError):
    """The vector store cannot be opened safely, or holds something unexpected."""


class IndexNotFoundError(IndexingError):
    """There is no active index at the configured location (run ``make index``)."""


class IndexLockedError(IndexingError):
    """Another indexing run holds the index lock."""


class IndexBuildError(IndexingError):
    """Building the index failed; the previous index, if any, is still the active one."""


# --- Phase 3, Steps 5-7: loading, search and evaluation -------------------------------------


class IncompatibleIndexError(IndexingError):
    """The persisted index cannot be queried with this embedder (model, recipe, dimension,
    metric or count differ, or an identity cannot be verified). Rebuild it with ``make index``.
    """


class StaleIndexError(IndexingError):
    """The persisted index no longer matches the repository (its nodes or HEAD changed).

    Citations would point to shifted lines; rebuild it with ``make index`` (unchanged nodes
    reuse their vectors, so it is cheap).
    """


class InvalidQueryError(IndexingError):
    """A search query or its parameters are unusable (empty query, invalid top-k, language)."""


class EvaluationError(LocalStackError):
    """Retrieval evaluation cannot run (Phase 3, Step 6)."""


class GoldenQueriesError(EvaluationError):
    """The golden queries file breaks its format; messages name the query id and the field,
    never the query text."""


class ReferencesError(EvaluationError):
    """The owner's RAGAS references file breaks its format or does not match the golden file
    (Phase 7, Step 3). Messages name the reference ID (or its position) and the field, never
    a sentence or a question; the CLI exits 2."""


# --- Phase 4, Steps 1-4: retrieval ---------------------------------------------------------


class RetrievalError(LocalStackError):
    """Base class for retrieval errors (Phase 4): lexical search, fusion and reranking."""


class RerankerUnavailableError(RetrievalError):
    """The reranker's files are missing, incomplete or not the pinned ones.

    Raised when the reranker is built (once, never per query). Provision it with
    ``make provision-reranker``; nothing is ever downloaded at run time.
    """


class RerankerInferenceError(RetrievalError):
    """The reranker ran but produced an unusable result (wrong shape, a non-finite score)."""


class TelemetryControlError(RetrievalError):
    """``onnxruntime`` was imported before its telemetry could be disabled.

    Its native OneDS client may then be uploading events, which the Python network guard
    cannot see. Import it only through ``src.retrieval.ort_loader.load_onnxruntime()``.
    """


class ProvisioningError(RerankerUnavailableError):
    """``make provision-reranker`` could not fetch or verify a pinned file (exit 36).

    Nothing unverified is ever left in place: a failed download leaves no file behind.
    """


class CandidateMismatchError(StaleIndexError):
    """The lexical index, the nodes and the vector index disagree (Phase 4, Step 2).

    Duplicate node IDs, a branch returning an ID twice or an ID the nodes do not have, or a
    lexical index built from other nodes than the loaded index. Exit 35, like any stale
    index: rebuild with ``make index`` and load the nodes from the same ingestion run.
    """


# --- Phase 5, Steps 1-5: local generation ---------------------------------------------------


class GenerationError(LocalStackError):
    """Base class for generation errors (Phase 5). Messages carry states and numbers only:
    never the question, the prompt, the answer or text copied from the server."""


class GenerationTimeoutError(GenerationError):
    """The model did not start (first-token deadline) or finish (total deadline) in time.

    Exit 40. A partial answer is never returned as complete; streaming consumers saw it
    marked as incomplete. Raise the deadline (FIRST_TOKEN_TIMEOUT_*, GENERATION_TIMEOUT_*),
    shorten the context or retry when the host is less busy.
    """


class ContextBudgetError(GenerationError):
    """The prompt does not fit: the question is over MAX_QUESTION_CHARS, no snippet fits the
    budget, or the server refused it with ``truncate:false`` (exit 41). Nothing is truncated."""


class InvalidResponseError(GenerationError):
    """The model's stream was unusable: an error line, no final object, a malformed line, an
    unknown ``done_reason`` or a blank answer (exit 42)."""


# --- Phase 7, Steps 1-5: the RAGAS judge and its environment --------------------------------
# Subclasses of existing errors, so that every exit code stays one the project (and the API's
# completeness test) already knows. Messages are fixed: never a prompt, a reference, an answer
# or text copied from the judge.


class JudgeTimeoutError(GenerationTimeoutError):
    """The RAGAS judge did not start or finish one call within its deadlines (exit 40). The
    evaluation records the metric as NaN with cause ``judge_timeout``; nothing is retried."""


class JudgeOutputError(InvalidResponseError):
    """The RAGAS judge answered, but not with usable JSON (exit 42): ``kind`` is
    ``invalid_json`` (not JSON, or an unusable stream), ``schema`` (JSON that breaks the
    schema) or ``cut`` (stopped by its output cap). The metric becomes NaN with that cause."""

    def __init__(self, kind: str) -> None:
        self.kind = kind
        super().__init__(f"the judge's answer is unusable ({kind}); nothing is retried")


class JudgeUnavailableError(OllamaUnavailableError):
    """The judge's Ollama server cannot be reached (exit 11): the evaluation stops, and its
    state stays resumable."""


class JudgeModelMismatchError(VerificationError):
    """The judge model's digest is not the one the evaluation was configured for (exit 13)."""


class EvaluationEnvironmentError(ConfigurationError):
    """The environment could send evaluation data elsewhere or change the evaluation (exit 10):
    an inherited ``OPENAI_*``, ``LANGCHAIN_*``, ``LANGSMITH_*`` or ``HF_*`` variable, or ragas
    imported with its telemetry on. The message names variables, never their values."""

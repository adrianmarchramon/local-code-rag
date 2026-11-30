"""Phase 4, Step 3: the reranker adapter, hermetic (no onnxruntime, no weights, no network).

A tiny ``tokenizers`` tokenizer built here reproduces XLM-R's pair layout
(``<s> A </s></s> B </s>``: 4 special tokens) and a fake session plays the ONNX model: its
logit for a row is the number of times the token ``answer`` appears. That is enough to test
the pair, the truncation, the batching, the ordering and every error path; the real model is
exercised by the integration test and the audit, in separate processes.
"""

from __future__ import annotations

import json
import logging
import math
import random
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest
from fake_reranker import FakeReranker
from tokenizers import Tokenizer, models, pre_tokenizers, processors

from src.config import RERANK_FILES, PinnedFile
from src.errors import InvalidQueryError, RerankerInferenceError, RerankerUnavailableError
from src.retrieval.ort_loader import OrtSessionOptions
from src.retrieval.reranker import Candidate, OnnxReranker, load_reranker, pair_document, sigmoid

SECRET = "sentinelqueryword"  # noqa: S105 (a sentinel, not a password)
WORDS = ["answer", "noise", "token", "check", "src", "a", "py", "b", "c", "f", SECRET, "def", "x"]


def _tokenizer() -> Tokenizer:
    vocab = {"<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3}
    vocab.update({w: i + 4 for i, w in enumerate(WORDS)})
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))  # noqa: S106 (a token name)
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.post_processor = processors.TemplateProcessing(
        single="<s> $A </s>",
        pair="<s> $A </s> </s> $B </s>",
        special_tokens=[("<s>", 0), ("</s>", 2)],
    )
    return tok


class _Arg:
    def __init__(self, name: str) -> None:
        self._name = name

    @property
    def name(self) -> str:
        return self._name


class _Session:
    """Logit = occurrences of 'answer' in the row (padding excluded through the mask)."""

    def __init__(
        self,
        inputs: Sequence[str] = ("input_ids", "attention_mask"),
        broken: str | None = None,
    ) -> None:
        self._inputs = [_Arg(n) for n in inputs]
        self.feeds: list[dict[str, tuple[int, ...]]] = []
        self.answer_id = WORDS.index("answer") + 4
        self._broken = broken

    def get_inputs(self) -> Sequence[_Arg]:
        return self._inputs

    def get_outputs(self) -> Sequence[_Arg]:
        return [_Arg("logits")]

    def run(
        self, output_names: Sequence[str] | None, input_feed: Mapping[str, npt.NDArray[np.int64]]
    ) -> Sequence[npt.NDArray[np.float32]]:
        self.feeds.append({k: v.shape for k, v in input_feed.items()})
        ids = input_feed["input_ids"]
        logits = (ids == self.answer_id).sum(axis=1).astype(np.float32).reshape(-1, 1)
        if self._broken == "nan":
            logits[0, 0] = np.nan
        if self._broken == "shape":
            logits = np.zeros((len(ids), 2), dtype=np.float32)
        return [logits]


def _cand(node_id: str, text: str, symbol: str | None = None, path: str = "src/a.py") -> Candidate:
    return Candidate(node_id, path, symbol, text)


def _reranker(
    session: _Session | None = None, *, max_length: int = 512, batch_size: int = 16
) -> OnnxReranker:
    return OnnxReranker(
        session or _Session(), _tokenizer(), max_length=max_length, batch_size=batch_size
    )


def test_the_pair_is_query_against_path_symbol_and_text() -> None:
    tok = _tokenizer()
    candidate = _cand("n1", "def f x", symbol="f")

    ids, cut = _reranker().encode_pair("token check", candidate)

    assert pair_document(candidate) == "src/a.py\nf\n\ndef f x"
    assert ids == tok.encode("token check", pair_document(candidate)).ids
    assert ids[0] == 0
    assert ids.count(2) == 3  # </s> after the query, </s> opening and closing the document
    assert not cut
    assert pair_document(_cand("n2", "x")) == "src/a.py\n\nx"


def test_only_the_document_tail_is_cut_and_it_matches_the_library_truncation() -> None:
    tok = _tokenizer()
    long = _cand("n1", " ".join(["noise"] * 40) + " answer")
    reranker = _reranker(max_length=16)

    ids, cut = reranker.encode_pair("token check", long)
    tok.enable_truncation(16, strategy="only_second")
    reference = tok.encode("token check", pair_document(long)).ids

    assert cut
    assert len(ids) == 16
    assert ids == reference
    assert ids[1:3] == tok.encode("token check", add_special_tokens=False).ids  # query intact


def test_a_query_that_leaves_no_room_is_a_usage_error_that_never_quotes_it() -> None:
    query = " ".join([SECRET] * 20)

    with pytest.raises(InvalidQueryError, match="leaves no room") as raised:
        _reranker(max_length=16).encode_pair(query, _cand("n1", "x"))
    assert SECRET not in str(raised.value)


def test_the_reranker_lifts_the_answer_over_more_overlapping_distractors() -> None:
    candidates = [
        _cand("n1", "token check token check noise"),  # shares more words with the query
        _cand("n2", "token noise"),
        _cand("n3", "answer"),  # the only chunk that answers, last in the input
    ]

    result = _reranker().rerank("token check", candidates, top_n=2)

    assert [s.node_id for s in result.ranked] == ["n3", "n1"]
    assert FakeReranker().rerank("token check", candidates, top_n=1).ranked[0].node_id == "n1"


def test_ties_break_by_node_id_and_scores_are_native_sigmoids() -> None:
    candidates = [_cand(f"n{i}", "answer answer" if i in (3, 7) else "noise") for i in range(9)]

    result = _reranker().rerank("token", candidates, top_n=3)

    assert [s.node_id for s in result.ranked] == ["n3", "n7", "n0"]
    top = result.ranked[0]
    assert type(top.score) is float
    assert type(top.logit) is float
    assert top.logit == 2.0
    assert top.score == pytest.approx(1 / (1 + math.exp(-2)))


def test_the_whole_union_is_scored_in_deterministic_batches_of_at_most_16() -> None:
    candidates = [_cand(f"n{i:02d}", "answer " * (i % 5) + "noise") for i in range(40)]
    session = _Session()
    result = _reranker(session, batch_size=16).rerank("token", candidates, top_n=5)
    shuffled = list(candidates)
    random.Random(7).shuffle(shuffled)  # noqa: S311 (test ordering, not security)
    again = _reranker(batch_size=16).rerank("token", shuffled, top_n=5)

    assert result.scored == 40
    assert result.batches == 3
    assert [shape["input_ids"][0] for shape in session.feeds] == [16, 16, 8]
    assert result.ranked == again.ranked


def test_truncated_pairs_are_counted_per_query() -> None:
    candidates = [_cand("n1", "noise " * 30), _cand("n2", "x"), _cand("n3", "noise " * 30)]

    result = _reranker(max_length=16).rerank("token", candidates, top_n=3)

    assert result.truncated == 2
    assert {s.node_id for s in result.ranked if s.truncated} == {"n1", "n3"}


@pytest.mark.parametrize(
    ("inputs", "expected"),
    [
        (("input_ids",), {"input_ids"}),
        (("input_ids", "attention_mask"), {"input_ids", "attention_mask"}),
        (
            ("input_ids", "attention_mask", "token_type_ids"),
            {"input_ids", "attention_mask", "token_type_ids"},
        ),
    ],
    ids=["ids_only", "with_mask", "with_types"],
)
def test_only_the_declared_inputs_are_fed(inputs: tuple[str, ...], expected: set[str]) -> None:
    session = _Session(inputs)

    _reranker(session).rerank("token", [_cand("n1", "answer")], top_n=1)

    assert set(session.feeds[0]) == expected


@pytest.mark.parametrize("broken", ["nan", "shape"])
def test_unusable_model_outputs_are_typed_errors(broken: str) -> None:
    with pytest.raises(RerankerInferenceError):
        _reranker(_Session(broken=broken)).rerank("token", [_cand("n1", "x")], top_n=1)


def test_bad_calls_and_bad_models_are_refused() -> None:
    reranker = _reranker()
    with pytest.raises(InvalidQueryError, match="repeat a node ID"):
        reranker.rerank("token", [_cand("n1", "x"), _cand("n1", "y")], top_n=1)
    with pytest.raises(InvalidQueryError, match="empty"):
        reranker.rerank("  ", [_cand("n1", "x")], top_n=1)
    with pytest.raises(InvalidQueryError, match="top_n"):
        reranker.rerank("token", [_cand("n1", "x")], top_n=0)
    assert reranker.rerank("token", [], top_n=5).ranked == ()
    with pytest.raises(RerankerUnavailableError, match="input_ids"):
        OnnxReranker(_Session(("attention_mask",)), _tokenizer())


def test_no_query_or_chunk_text_reaches_the_logs(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)

    _reranker().rerank(f"token {SECRET}", [_cand("n1", f"answer {SECRET}")], top_n=1)

    assert "rerank.done" in caplog.text
    assert SECRET not in caplog.text


def test_sigmoid_is_stable_at_the_extremes() -> None:
    assert sigmoid(0.0) == 0.5
    assert sigmoid(-1000.0) == 0.0
    assert sigmoid(1000.0) == 1.0


# --- the factory, with a fake onnxruntime module ------------------------------------------------


class _Options:
    enable_profiling = True
    log_severity_level = 0
    intra_op_num_threads = 0
    inter_op_num_threads = 0


class _FakeOrt:
    def __init__(self) -> None:
        self.created: list[tuple[str, tuple[str, ...], OrtSessionOptions]] = []

    def SessionOptions(self) -> _Options:  # noqa: N802 (the library's name)
        return _Options()

    def InferenceSession(  # noqa: N802 (the library's name)
        self, path: str, sess_options: OrtSessionOptions, providers: Sequence[str]
    ) -> _Session:
        self.created.append((path, tuple(providers), sess_options))
        return _Session()

    def set_default_logger_severity(self, severity: int) -> None:
        return None

    def get_version_string(self) -> str:
        return "fake"


def _model_dir(tmp_path: Path) -> tuple[Path, tuple[PinnedFile, PinnedFile]]:
    import hashlib

    directory = tmp_path / "model"
    (directory / "onnx").mkdir(parents=True)
    weights = b"not really onnx"
    (directory / "onnx" / "model.onnx").write_bytes(weights)
    _tokenizer().save(str(directory / "tokenizer.json"))
    tokenizer_bytes = (directory / "tokenizer.json").read_bytes()
    files = (
        PinnedFile("onnx/model.onnx", len(weights), hashlib.sha256(weights).hexdigest()),
        PinnedFile(
            "tokenizer.json", len(tokenizer_bytes), hashlib.sha256(tokenizer_bytes).hexdigest()
        ),
    )
    return directory, files


def test_the_factory_verifies_then_builds_a_cpu_only_quiet_session(tmp_path: Path) -> None:
    directory, files = _model_dir(tmp_path)
    ort = _FakeOrt()

    reranker = load_reranker(directory, files=files, ort_loader=lambda: ort, threads=2)

    path, providers, options = ort.created[0]
    assert path == str(directory / "onnx" / "model.onnx")
    assert providers == ("CPUExecutionProvider",)
    assert options.enable_profiling is False
    assert options.log_severity_level == 3
    assert options.intra_op_num_threads == 2
    assert reranker.rerank("token", [_cand("n1", "answer")], top_n=1).ranked[0].logit == 1.0
    assert "onnxruntime" not in sys.modules


def test_the_factory_loads_from_a_read_only_directory(tmp_path: Path) -> None:
    """Phase 4 Step 5 (F4-R4): weights mounted read-only (Docker) load without any write."""
    directory, files = _model_dir(tmp_path)
    paths = [directory / f.path for f in files]
    for path in paths:
        path.chmod(0o400)
    for folder in (directory / "onnx", directory):
        folder.chmod(0o500)
    try:
        reranker = load_reranker(directory, files=files, ort_loader=_FakeOrt)

        assert reranker.rerank("token", [_cand("n1", "answer")], top_n=1).ranked
        assert sorted(p.name for p in directory.rglob("*")) == [
            "model.onnx",
            "onnx",
            "tokenizer.json",
        ]
    finally:
        for folder in (directory, directory / "onnx"):
            folder.chmod(0o700)


@pytest.mark.parametrize("damage", ["missing", "size", "content", "symlink"])
def test_the_factory_refuses_missing_or_altered_files_before_onnxruntime(
    tmp_path: Path, damage: str
) -> None:
    directory, files = _model_dir(tmp_path)
    weights = directory / "onnx" / "model.onnx"
    if damage == "missing":
        weights.unlink()
    elif damage == "size":
        weights.write_bytes(b"short")
    elif damage == "content":
        weights.write_bytes(b"NOT really onnx")
    else:
        real = tmp_path / "elsewhere.onnx"
        real.write_bytes(b"not really onnx")
        weights.unlink()
        weights.symlink_to(real)
    loaded: list[int] = []

    def loader() -> _FakeOrt:
        loaded.append(1)
        return _FakeOrt()

    with pytest.raises(RerankerUnavailableError, match="make provision-reranker"):
        load_reranker(directory, files=files, ort_loader=loader)

    assert loaded == []  # onnxruntime is never imported for unverified files


def test_the_pinned_files_are_the_published_ones() -> None:
    by_path = {f.path: f for f in RERANK_FILES}

    assert set(by_path) == {"onnx/model.onnx", "tokenizer.json"}
    assert by_path["onnx/model.onnx"].size == 1_112_459_588
    assert by_path["onnx/model.onnx"].sha256.startswith("15b9a8c3")
    assert by_path["tokenizer.json"].sha256.startswith("9eb652ac")
    assert json.dumps([f.path for f in RERANK_FILES]) == '["onnx/model.onnx", "tokenizer.json"]'

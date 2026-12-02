"""Deterministic fake of the project's LLM (Phase 5): no Ollama, no network, no model.

It satisfies :class:`src.generation.types.LocalLLM`. Each call takes the next scripted item
(the last one repeats): a :class:`FakeReply` (text and ``done_reason``), a function of the
prompt that returns one, a :class:`FakePartial` (streams, then raises) or an exception to
raise (a deadline, a context that does not fit, an invalid response...). A blank reply
behaves like the real client and raises :class:`InvalidResponseError`. ``on_token``
receives the text word by word, as a stream would. Every prompt received is recorded.

Not a test module (pytest does not collect it).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from src.errors import InvalidResponseError
from src.generation.types import DONE_STOP, Completion, Prompt, TokenCallback

FAKE_MODEL = "fake-llm"


@dataclass(frozen=True)
class FakeReply:
    text: str
    done_reason: str = DONE_STOP


@dataclass(frozen=True)
class FakePartial:
    """Streams ``text`` and then raises ``error`` (a deadline that expires mid-answer)."""

    text: str
    error: BaseException


Reply = FakeReply | str
ScriptItem = Reply | BaseException | FakePartial | Callable[[Prompt], Reply]


def _stream(text: str, on_token: TokenCallback | None) -> None:
    if on_token is not None:
        for index, word in enumerate(text.split(" ")):
            on_token(word if index == 0 else " " + word)


class FakeLLM:
    def __init__(self, script: Sequence[ScriptItem] = ("ok [1]",)) -> None:
        if not script:
            raise ValueError("the script needs at least one item")
        self._script = list(script)
        self._calls = 0
        self.prompts: list[Prompt] = []

    @property
    def calls(self) -> int:
        return self._calls

    def complete(self, prompt: Prompt, *, on_token: TokenCallback | None = None) -> Completion:
        self.prompts.append(prompt)
        item = self._script[min(self._calls, len(self._script) - 1)]
        self._calls += 1
        if isinstance(item, BaseException):
            raise item
        if isinstance(item, FakePartial):
            _stream(item.text, on_token)
            raise item.error
        if callable(item):
            item = item(prompt)  # a reply computed from the prompt (e.g. which [n] to cite)
        reply = FakeReply(item) if isinstance(item, str) else item
        if not reply.text.strip():
            raise InvalidResponseError("the fake model returned a blank answer")
        _stream(reply.text, on_token)
        return Completion(
            text=reply.text,
            done_reason=reply.done_reason,
            model=FAKE_MODEL,
            model_digest=None,
            prompt_eval_count=len(prompt.system + prompt.user) // 3,
            prompt_eval_cached_count=0,
            eval_count=len(reply.text.split()),
            total_duration_ns=1_000_000,
            load_duration_ns=0,
            prompt_eval_duration_ns=500_000,
            eval_duration_ns=500_000,
            first_token_ms=1.0,
        )

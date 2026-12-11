"""Phase 7, Steps 1 and 5 (B3): what RAGAS judges, captured from the path the API serves.

Pure functions over what :func:`src.generation.answer.answer_question` produced for one
question, observed through :class:`src.evaluation.generation.CapturingLLM`:

* :func:`contexts_for`: the contexts the model saw, one per :class:`SnippetRef` of
  ``Prompt.snippets``, in ``[n]`` order, each ``neutralize(node.get_content())[0]`` (measured
  in the preparation: this is exactly the text of the prompt, special-token look-alikes
  rewritten). Never the retrieved candidates, never the snippets the budget left out.
  :func:`contexts_in_prompt` checks that each one appears literally in ``Prompt.user``.
* :func:`strip_footer`: the shown answer without its footer. The footer is recomputed with
  the very functions that wrote it, ``footer(judge(prompt, completion), len(prompt.omitted))``
  (imported from ``src/generation``, not copied), and removed only if ``Answer.text`` ends with
  it exactly; otherwise ``None`` (no parsing heuristics, no cutting by eye).
* :func:`capture`: one :class:`Capture`: the segment flags, the exclusion that keeps a sample
  out of RAGAS (``generation_error``, ``no_context``, ``footer_mismatch``, ``context_mismatch``)
  and, for the private state only, the body and the contexts. ``raw_text`` is never kept.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Final

from src.generation.prompt import neutralize
from src.generation.render import footer
from src.generation.types import Completion, Prompt
from src.generation.verdict import AnswerStatus, judge

if TYPE_CHECKING:
    from llama_index.core.schema import BaseNode

    from src.evaluation.generation import QuestionResult
    from src.evaluation.generation_golden import GenerationQuestion
    from src.generation.answer import Answer

EXCLUSIONS: Final = ("generation_error", "no_context", "footer_mismatch", "context_mismatch")


@dataclass(frozen=True, slots=True)
class Capture:
    """Stage 1 for one question. ``response`` and ``contexts`` are content: private state only."""

    id: str
    split: str
    lang: str
    kind: str
    status: str | None  # answered | abstained; None after a generation error
    error: str | None  # GENERATION_TIMEOUT | CONTEXT_BUDGET | INVALID_RESPONSE
    complete: bool
    warnings: tuple[str, ...]
    snippets: int
    omitted: int
    exclusion: str | None
    seconds: float
    prompt_eval_count: int | None
    eval_count: int | None
    attempts: int  # 2 after the one retry of a generation timeout (owner's F7-C5)
    response: str = field(repr=False)
    contexts: tuple[str, ...] = field(repr=False)

    @property
    def abstained(self) -> bool:
        return self.status == AnswerStatus.ABSTAINED.value

    def to_dict(self) -> dict[str, object]:
        body = dataclasses.asdict(self)
        body["warnings"] = list(self.warnings)
        body["contexts"] = list(self.contexts)
        return body

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> Capture:
        values = dict(raw)
        values["warnings"] = tuple(values["warnings"])  # type: ignore[arg-type]  # JSON list
        values["contexts"] = tuple(values["contexts"])  # type: ignore[arg-type]  # JSON list
        return cls(**values)  # type: ignore[arg-type]  # written by to_dict() of this class


def contexts_for(prompt: Prompt, nodes_by_id: Mapping[str, BaseNode]) -> tuple[str, ...]:
    """The text of every snippet the model saw, in ``[n]`` order, as the prompt carries it."""
    return tuple(neutralize(nodes_by_id[s.node_id].get_content())[0] for s in prompt.snippets)


def contexts_in_prompt(prompt: Prompt, contexts: Sequence[str]) -> bool:
    """Whether each context appears literally (between its fence lines) in the prompt."""
    return len(contexts) == len(prompt.snippets) and all(
        f"\n{context}\n" in prompt.user for context in contexts
    )


def strip_footer(text: str, prompt: Prompt, completion: Completion) -> str | None:
    """``text`` without the footer the generation appended, or None if it does not end so."""
    tail = footer(judge(prompt, completion), len(prompt.omitted))
    if not text.endswith(tail):
        return None
    return text[: len(text) - len(tail)]


def capture(
    question: GenerationQuestion,
    result: QuestionResult,
    answer: Answer | None,
    prompt: Prompt | None,
    completion: Completion | None,
    nodes_by_id: Mapping[str, BaseNode],
    *,
    attempts: int = 1,
) -> Capture:
    """One question's stage-1 record (see the module docstring)."""
    exclusion: str | None = None
    response = ""
    contexts: tuple[str, ...] = ()
    if answer is None:
        exclusion = "generation_error"
    elif prompt is None or completion is None:
        exclusion = "no_context"  # nothing was retrieved: the model was not called
    else:
        contexts = contexts_for(prompt, nodes_by_id)
        body = strip_footer(answer.text, prompt, completion)
        if body is None:
            exclusion = "footer_mismatch"
        elif not contexts_in_prompt(prompt, contexts):
            exclusion = "context_mismatch"
        else:
            response = body
    if exclusion is not None:
        response, contexts = "", ()
    return Capture(
        id=question.id,
        split=question.split,
        lang=question.lang,
        kind=question.kind,
        status=result.status,
        error=result.error,
        complete=result.complete,
        warnings=result.warnings,
        snippets=0 if prompt is None else len(prompt.snippets),
        omitted=result.omitted,
        exclusion=exclusion,
        seconds=result.seconds,
        prompt_eval_count=result.prompt_eval_count,
        eval_count=result.eval_count,
        attempts=attempts,
        response=response,
        contexts=contexts,
    )

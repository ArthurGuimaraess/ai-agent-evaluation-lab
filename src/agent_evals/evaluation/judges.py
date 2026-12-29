from __future__ import annotations

import contextlib
import re
from dataclasses import dataclass
from typing import Iterator

from agent_evals.domain.models import JudgeRequest, ToolDefinition
from agent_evals.providers.base import ModelProvider


@dataclass(frozen=True)
class JudgeSpec:
    kind: str
    positive_label: str
    negative_label: str


TOOL_CALL_JUDGE = JudgeSpec("tool_call", "correct", "incorrect")
CLARITY_JUDGE = JudgeSpec("clarity", "clear", "unclear")
ENTITY_JUDGE = JudgeSpec("entity", "correct", "incorrect")

JUDGE_LABELS: dict[str, tuple[str, str]] = {
    TOOL_CALL_JUDGE.kind: (TOOL_CALL_JUDGE.positive_label, TOOL_CALL_JUDGE.negative_label),
    CLARITY_JUDGE.kind: (CLARITY_JUDGE.positive_label, CLARITY_JUDGE.negative_label),
    ENTITY_JUDGE.kind: (ENTITY_JUDGE.positive_label, ENTITY_JUDGE.negative_label),
}

_EXPLANATION_RE = re.compile(r"Explanation\s*:\s*(.*)", re.IGNORECASE | re.DOTALL)
_FIRST_WORD_RE = re.compile(r"^[\s*_`\"'(\[]*([A-Za-z]+)(?![A-Za-z])")


@dataclass(frozen=True)
class JudgeVerdict:
    spec: JudgeSpec
    label: str | None
    score: float
    explanation: str

    @property
    def stored_label(self) -> str:
        return self.label if self.label is not None else self.spec.negative_label


def parse_judge_reply(reply: str, spec: JudgeSpec) -> JudgeVerdict:
    """Read a label from the first word and an optional Explanation section."""
    text = (reply or "").strip()
    first_word = ""
    if text:
        match = _FIRST_WORD_RE.match(text)
        if match:
            first_word = match.group(1).lower()

    explanation = ""
    explanation_match = _EXPLANATION_RE.search(text)
    if explanation_match:
        explanation = explanation_match.group(1).strip()

    if first_word == spec.positive_label:
        return JudgeVerdict(spec=spec, label=first_word, score=1.0, explanation=explanation)
    if first_word == spec.negative_label:
        return JudgeVerdict(spec=spec, label=first_word, score=0.0, explanation=explanation)
    return JudgeVerdict(spec=spec, label=None, score=0.0, explanation=explanation)


def score_judge_reply(reply: str, spec: JudgeSpec) -> float:
    return parse_judge_reply(reply, spec).score


def _format_tool_definitions(tool_definitions: list[ToolDefinition]) -> str:
    lines: list[str] = []
    for definition in tool_definitions:
        lines.append(f"- {definition.name}: {definition.description}")
        lines.append(f"  parameters: {definition.parameters}")
    return "\n".join(lines)


def build_judge_prompt(request: JudgeRequest) -> str:
    if request.kind == "tool_call":
        if request.tool_call is None:
            raise ValueError("tool_call judge request requires a tool call")
        definitions = _format_tool_definitions(request.tool_definitions)
        return (
            "You are evaluating one tool call made by a sales-data assistant.\n\n"
            f"Question:\n{request.question}\n\n"
            f"Tool call:\nname: {request.tool_call.name}\n"
            f"arguments: {request.tool_call.arguments}\n\n"
            f"All tool definitions offered to the assistant:\n{definitions}\n\n"
            "Decide whether this tool call is correct. Answer with one word from these two labels:\n"
            "- correct: the tool and its arguments would help answer the question, and every "
            "argument fits the tool definition and the question.\n"
            "- incorrect: the tool would not answer the question, uses information not in the "
            "question, or has parameter values that do not fit the tool definitions.\n\n"
            "Write exactly one word on the first line: correct or incorrect.\n"
            "Then write a brief reason on the next line starting with \"Explanation:\".\n"
        )
    if request.kind == "clarity":
        return (
            "You are evaluating the clarity of a sales-data assistant's final answer.\n\n"
            f"Question:\n{request.question}\n\n"
            f"Final answer:\n{request.final_output or ''}\n\n"
            "Decide whether the final answer is clear. Answer with one word from these two labels:\n"
            "- clear: precise, coherent, and directly answers the question.\n"
            "- unclear: ambiguous, poorly organized, or not effectively communicated.\n\n"
            "Write exactly one word on the first line: clear or unclear.\n"
            "Then write a brief reason on the next line starting with \"Explanation:\".\n"
        )
    if request.kind == "entity":
        return (
            "You are evaluating whether a sales-data assistant's final answer names entities "
            "correctly.\n\n"
            f"Question:\n{request.question}\n\n"
            f"Final answer:\n{request.final_output or ''}\n\n"
            "Decide whether every entity in the answer (store, product, date, or name) is "
            "correctly named and fits the question's context. Answer with one word from these "
            "two labels:\n"
            "- correct: every entity is correctly named and fits the question's context.\n"
            "- incorrect: at least one entity is misnamed, mixed up, or does not fit the "
            "question's context.\n\n"
            "Write exactly one word on the first line: correct or incorrect.\n"
            "Then write a brief reason on the next line starting with \"Explanation:\".\n"
        )
    raise ValueError(f"unknown judge kind: {request.kind!r}")


@contextlib.contextmanager
def judge_tracing_suppressed() -> Iterator[None]:
    """Defence in depth: judge calls never belong to the agent's trace."""
    try:
        from openinference.instrumentation import suppress_tracing
    except Exception:
        yield
        return
    with suppress_tracing():
        yield


def run_judge(
    provider: ModelProvider,
    request: JudgeRequest,
    *,
    model: str,
) -> JudgeVerdict:
    spec = {
        "tool_call": TOOL_CALL_JUDGE,
        "clarity": CLARITY_JUDGE,
        "entity": ENTITY_JUDGE,
    }[request.kind]
    composed = request.model_copy(update={"prompt": build_judge_prompt(request)})
    with judge_tracing_suppressed():
        reply = provider.judge(composed, model=model)
    return parse_judge_reply(reply, spec)

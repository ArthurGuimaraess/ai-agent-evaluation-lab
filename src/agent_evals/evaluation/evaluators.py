from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from agent_evals.config import Settings
from agent_evals.domain.models import (
    JudgeRequest,
    RunRecord,
    ToolCallRecord,
    ToolDefinition,
)
from agent_evals.evaluation.judges import (
    CLARITY_JUDGE,
    ENTITY_JUDGE,
    TOOL_CALL_JUDGE,
    JudgeVerdict,
    run_judge,
)
from agent_evals.evaluation.sandbox import run_chart_code
from agent_evals.providers.base import ModelProvider

FUNCTION_CALLING_EVAL = "function_calling_eval"
EVALUATE_SQL_RESULT = "evaluate_sql_result"
EVALUATE_CLARITY = "evaluate_clarity"
EVALUATE_ENTITY_CORRECTNESS = "evaluate_entity_correctness"
CODE_IS_RUNNABLE = "code_is_runnable"
OVERALL_EVALUATOR_NAMES = [
    FUNCTION_CALLING_EVAL,
    EVALUATE_SQL_RESULT,
    EVALUATE_CLARITY,
    EVALUATE_ENTITY_CORRECTNESS,
    CODE_IS_RUNNABLE,
]
CONVERGENCE_EVAL = "Convergence Eval"

FAILED_EXPLANATION = "Run failed: no record was returned."
NO_TOOL_CALLS_EXPLANATION = "The run made no tool calls."


def record_from_output(output: Any) -> RunRecord | None:
    if output is None:
        return None
    if isinstance(output, RunRecord):
        return output
    if isinstance(output, str):
        try:
            output = json.loads(output)
        except json.JSONDecodeError:
            return None
    if isinstance(output, dict):
        try:
            return RunRecord.model_validate(output)
        except ValidationError:
            return None
    return None


def first_tool_response(record: RunRecord, tool_name: str) -> str | None:
    for response in record.tool_responses:
        if response.tool_name == tool_name:
            return response.tool_response
    return None


def digits_only(text: str) -> str:
    return re.sub(r"\D", "", text or "")


def score_sql_result(record: RunRecord | None, expected_sql_result: str | None) -> float:
    if record is None:
        return 0.0
    actual = first_tool_response(record, "lookup_sales_data")
    if actual is None:
        return 1.0
    if expected_sql_result is None:
        return 0.0
    return 1.0 if digits_only(actual) == digits_only(expected_sql_result) else 0.0


def score_code_is_runnable(record: RunRecord | None, timeout_seconds: float) -> float:
    if record is None:
        return 0.0
    code = first_tool_response(record, "generate_visualization")
    if code is None:
        return 1.0
    result = run_chart_code(code, timeout_seconds=timeout_seconds)
    return 1.0 if result.ok else 0.0


def judge_tool_calls(
    provider: ModelProvider,
    *,
    model: str,
    question: str,
    record: RunRecord,
    tool_definitions: list[ToolDefinition],
) -> list[tuple[ToolCallRecord, JudgeVerdict]]:
    results: list[tuple[ToolCallRecord, JudgeVerdict]] = []
    for call in record.tool_calls:
        request = JudgeRequest(
            kind="tool_call",
            prompt="",
            question=question,
            tool_call=call,
            tool_definitions=tool_definitions,
        )
        results.append((call, run_judge(provider, request, model=model)))
    return results


def score_function_calling_eval(
    provider: ModelProvider,
    *,
    model: str,
    question: str,
    record: RunRecord | None,
    tool_definitions: list[ToolDefinition],
) -> float:
    if record is None or not record.tool_calls:
        return 0.0
    verdicts = judge_tool_calls(
        provider,
        model=model,
        question=question,
        record=record,
        tool_definitions=tool_definitions,
    )
    return sum(verdict.score for _, verdict in verdicts) / len(verdicts)


def judge_clarity(
    provider: ModelProvider,
    *,
    model: str,
    question: str,
    record: RunRecord,
) -> JudgeVerdict:
    request = JudgeRequest(
        kind="clarity", prompt="", question=question, final_output=record.final_output
    )
    return run_judge(provider, request, model=model)


def judge_entity(
    provider: ModelProvider,
    *,
    model: str,
    question: str,
    record: RunRecord,
) -> JudgeVerdict:
    request = JudgeRequest(
        kind="entity", prompt="", question=question, final_output=record.final_output
    )
    return run_judge(provider, request, model=model)


def _judge_annotation(_name: str, verdict: JudgeVerdict, **metadata: Any) -> dict[str, Any]:
    annotation: dict[str, Any] = {
        "label": verdict.stored_label,
        "score": verdict.score,
        "explanation": verdict.explanation,
    }
    if metadata:
        annotation["metadata"] = metadata
    return annotation


def _no_record_annotation(name: str, negative_label: str | None = None) -> dict[str, Any]:
    annotation: dict[str, Any] = {
        "name": name,
        "score": 0.0,
        "explanation": FAILED_EXPLANATION,
    }
    if negative_label is not None:
        annotation["label"] = negative_label
    return annotation


def _question_from(input_data: Any, record: RunRecord | None) -> str:
    if isinstance(input_data, dict) and isinstance(input_data.get("question"), str):
        return input_data["question"]
    if record is not None:
        return record.question
    return ""


class OverallEvaluators:
    """Five evaluators bound to one provider for the overall experiment."""

    def __init__(
        self,
        settings: Settings,
        provider: ModelProvider,
        tool_definitions: list[ToolDefinition],
    ) -> None:
        self.settings = settings
        self.provider = provider
        self.model = settings.judge_model
        self.tool_definitions = tool_definitions

    def as_mapping(self) -> dict[str, Any]:
        return {
            FUNCTION_CALLING_EVAL: self.function_calling_eval,
            EVALUATE_SQL_RESULT: self.evaluate_sql_result,
            EVALUATE_CLARITY: self.evaluate_clarity,
            EVALUATE_ENTITY_CORRECTNESS: self.evaluate_entity_correctness,
            CODE_IS_RUNNABLE: self.code_is_runnable,
        }

    def function_calling_eval(
        self, *, input: Any, output: Any
    ) -> list[dict[str, Any]]:
        record = record_from_output(output)
        if record is None:
            return [
                _no_record_annotation(
                    FUNCTION_CALLING_EVAL, TOOL_CALL_JUDGE.negative_label
                )
            ]
        if not record.tool_calls:
            return [
                {
                    "name": FUNCTION_CALLING_EVAL,
                    "label": TOOL_CALL_JUDGE.negative_label,
                    "score": 0.0,
                    "explanation": NO_TOOL_CALLS_EXPLANATION,
                }
            ]
        question = _question_from(input, record)
        judged = judge_tool_calls(
            self.provider,
            model=self.model,
            question=question,
            record=record,
            tool_definitions=self.tool_definitions,
        )
        return [
            _judge_annotation(
                FUNCTION_CALLING_EVAL,
                verdict,
                tool_name=call.name,
                tool_call_index=index,
            )
            for index, (call, verdict) in enumerate(judged)
        ]

    def evaluate_sql_result(
        self, *, input: Any, output: Any, expected: Any
    ) -> dict[str, Any]:
        record = record_from_output(output)
        if record is None:
            return _no_record_annotation(EVALUATE_SQL_RESULT)
        expected_sql_result = None
        if isinstance(expected, dict):
            value = expected.get("sql_result")
            if isinstance(value, str):
                expected_sql_result = value
        score = score_sql_result(record, expected_sql_result)
        return {"name": EVALUATE_SQL_RESULT, "score": score}

    def evaluate_clarity(self, *, input: Any, output: Any) -> dict[str, Any]:
        record = record_from_output(output)
        if record is None:
            return _no_record_annotation(
                EVALUATE_CLARITY, CLARITY_JUDGE.negative_label
            )
        verdict = judge_clarity(
            self.provider,
            model=self.model,
            question=_question_from(input, record),
            record=record,
        )
        return _judge_annotation(EVALUATE_CLARITY, verdict)

    def evaluate_entity_correctness(
        self, *, input: Any, output: Any
    ) -> dict[str, Any]:
        record = record_from_output(output)
        if record is None:
            return _no_record_annotation(
                EVALUATE_ENTITY_CORRECTNESS, ENTITY_JUDGE.negative_label
            )
        verdict = judge_entity(
            self.provider,
            model=self.model,
            question=_question_from(input, record),
            record=record,
        )
        return _judge_annotation(EVALUATE_ENTITY_CORRECTNESS, verdict)

    def code_is_runnable(self, output: Any) -> dict[str, Any]:
        record = record_from_output(output)
        if record is None:
            return _no_record_annotation(CODE_IS_RUNNABLE)
        score = score_code_is_runnable(
            record, self.settings.code_run_timeout_seconds
        )
        return {"name": CODE_IS_RUNNABLE, "score": score}


def evaluate_overall_record(
    evaluators: OverallEvaluators,
    *,
    question: str,
    sql_result: str | None,
    record: RunRecord | None,
) -> dict[str, float]:
    """Direct evaluation used by tests and helper calls (same rules as Phoenix)."""
    input_data = {"question": question}
    expected = {"sql_result": sql_result} if sql_result is not None else {}
    output = record.model_dump(mode="json") if record is not None else None

    call_annotations = evaluators.function_calling_eval(input=input_data, output=output)
    call_score = (
        sum(float(item["score"]) for item in call_annotations) / len(call_annotations)
        if call_annotations
        else 0.0
    )
    return {
        FUNCTION_CALLING_EVAL: call_score,
        EVALUATE_SQL_RESULT: evaluators.evaluate_sql_result(
            input=input_data, output=output, expected=expected
        )["score"],
        EVALUATE_CLARITY: evaluators.evaluate_clarity(
            input=input_data, output=output
        )["score"],
        EVALUATE_ENTITY_CORRECTNESS: evaluators.evaluate_entity_correctness(
            input=input_data, output=output
        )["score"],
        CODE_IS_RUNNABLE: evaluators.code_is_runnable(output=output)["score"],
    }


@dataclass(frozen=True)
class PathSummary:
    optimal_path_length: int
    cases: list[dict[str, Any]]
    mean: float


def compute_path_summary(outputs: list[tuple[str, Any]]) -> PathSummary:
    """Compute optimal path length, per-case scores and mean across a version's runs."""
    records = [record_from_output(output) for _, output in outputs]
    completed_lengths = [record.path_length for record in records if record is not None]
    optimal = min(completed_lengths) if completed_lengths else 0
    cases: list[dict[str, Any]] = []
    scores: list[float] = []
    for (question, _), record in zip(outputs, records):
        if record is None:
            score = 0.0
            cases.append(
                {
                    "question": question,
                    "path_length": None,
                    "failed": True,
                    "score": score,
                }
            )
        else:
            score = (optimal / record.path_length) if optimal > 0 else 0.0
            cases.append(
                {
                    "question": question,
                    "path_length": record.path_length,
                    "failed": False,
                    "score": score,
                }
            )
        scores.append(score)
    mean = sum(scores) / len(scores) if scores else 0.0
    return PathSummary(optimal_path_length=optimal, cases=cases, mean=mean)

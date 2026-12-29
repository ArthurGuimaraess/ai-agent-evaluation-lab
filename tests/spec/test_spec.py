from __future__ import annotations

import dataclasses
import json
import math
import re
import time
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from agent_evals.agent.prompts import tool_definitions
from agent_evals.cli import main as cli_main
from agent_evals.config import Settings
from agent_evals.data.datasets import (
    FINAL_ANSWERS,
    OVERALL_QUESTIONS,
    REFERENCE_SQL_BY_QUESTION,
    SIMILAR_QUESTION_TEXTS,
    TEST_ONLY_QUESTIONS,
)
from agent_evals.data.sales import SalesDatabase, clean_sql
from agent_evals.domain.models import (
    ChartConfig,
    JudgeRequest,
    RunRecord,
    StoredMessage,
    ToolCallRecord,
    ToolDefinition,
    ToolResponseRecord,
)
from agent_evals.errors import AgentRunError
from agent_evals.evaluation.evaluators import (
    FUNCTION_CALLING_EVAL,
    OverallEvaluators,
    evaluate_overall_record,
    score_code_is_runnable,
    score_sql_result,
)
from agent_evals.evaluation.judges import (
    CLARITY_JUDGE,
    ENTITY_JUDGE,
    JUDGE_LABELS,
    TOOL_CALL_JUDGE,
    build_judge_prompt,
    parse_judge_reply,
    score_judge_reply,
)
from agent_evals.evaluation.results import load_results
from agent_evals.evaluation.runner import ask
from agent_evals.setup import run_setup
from agent_evals.presentation.comparison import COMPARE_COLUMNS
from tests.conftest import TestEnvironment, wait_for_spans
from tests.support.scripted_provider import ScriptedProvider

O1 = OVERALL_QUESTIONS[0][1]
O2 = OVERALL_QUESTIONS[1][1]
O3 = OVERALL_QUESTIONS[2][1]
O4 = OVERALL_QUESTIONS[3][1]
O5 = OVERALL_QUESTIONS[4][1]
O6 = OVERALL_QUESTIONS[5][1]
O7 = OVERALL_QUESTIONS[6][1]
K1 = SIMILAR_QUESTION_TEXTS[0]
K4 = SIMILAR_QUESTION_TEXTS[3]
K5 = SIMILAR_QUESTION_TEXTS[4]
K6 = SIMILAR_QUESTION_TEXTS[5]


def _close(actual: float, expected: float, tolerance: float = 1e-6) -> bool:
    return math.isclose(actual, expected, rel_tol=tolerance, abs_tol=tolerance)


def _overall_case(results: Any, question: str) -> Any:
    for case in results.overall.cases:
        if case.question == question:
            return case
    raise AssertionError(f"overall case not found: {question}")


def _path_case(results: Any, question: str) -> Any:
    for case in results.path.cases:
        if case.question == question:
            return case
    raise AssertionError(f"path case not found: {question}")


def _get(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _decode_mapping(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            decoded = json.loads(value)
        except json.JSONDecodeError:
            return {}
        return decoded if isinstance(decoded, dict) else {}
    return {}


def _all_strings(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        strings: list[str] = []
        for key, item in value.items():
            strings.extend(_all_strings(key))
            strings.extend(_all_strings(item))
        return strings
    if isinstance(value, (list, tuple)):
        strings = []
        for item in value:
            strings.extend(_all_strings(item))
        return strings
    return [str(value)]


def _overall_experiments(env: TestEnvironment, name: str) -> list[Any]:
    datasets = json.loads(env.settings.state_file.read_text(encoding="utf-8"))["datasets"]
    dataset_id = datasets["overall"]["id"]
    return [
        experiment
        for experiment in env.client.experiments.list(dataset_id=dataset_id)
        if _get(experiment, "name") == name
    ]


def _path_experiments(env: TestEnvironment, name: str) -> list[Any]:
    datasets = json.loads(env.settings.state_file.read_text(encoding="utf-8"))["datasets"]
    dataset_id = datasets["convergence"]["id"]
    return [
        experiment
        for experiment in env.client.experiments.list(dataset_id=dataset_id)
        if _get(experiment, "name") == name
    ]


def _ran_experiment(env: TestEnvironment, dataset_key: str, name: str) -> dict[str, Any]:
    if dataset_key == "overall":
        experiments = _overall_experiments(env, name)
    else:
        experiments = _path_experiments(env, name)
    assert experiments, f"experiment {name!r} not found"
    experiment_id = _get(experiments[0], "id")
    return env.client.experiments.get_experiment(experiment_id=experiment_id)


def _make_record_with_visualization(code: str) -> RunRecord:
    return RunRecord(
        question="draw",
        tool_calls=[ToolCallRecord(name="generate_visualization", arguments={})],
        tool_responses=[
            ToolResponseRecord(tool_name="generate_visualization", tool_response=code)
        ],
        final_output=code,
        unchanged_messages=[
            StoredMessage(role="user", content="draw"),
            StoredMessage(role="assistant", content=code),
        ],
        path_length=2,
    )


def test_t01_setup_creates_expected_files_and_is_idempotent(env: TestEnvironment) -> None:
    env.ensure_backend()
    assert not env.settings.data_file.exists()
    assert not env.settings.overall_questions_file.exists()
    assert not env.settings.convergence_questions_file.exists()

    first = run_setup(env.settings, tracing=env.backend, client=env.client)
    env.setup_summary = first

    frame = pd.read_parquet(env.settings.data_file)
    assert len(frame) == 10
    assert list(frame.columns) == [
        "Store_Number",
        "SKU_Coded",
        "Sold_Date",
        "Qty_Sold",
        "Total_Sale_Value",
        "On_Promo",
    ]

    overall = json.loads(env.settings.overall_questions_file.read_text(encoding="utf-8"))
    convergence = json.loads(
        env.settings.convergence_questions_file.read_text(encoding="utf-8")
    )
    assert len(overall) == 7
    assert len(convergence) == 6

    assert (env.settings.versions_dir / "v1.json").is_file()
    assert (env.settings.versions_dir / "v2.json").is_file()
    assert env.settings.results_dir.is_dir()

    overall_bytes = env.settings.overall_questions_file.read_bytes()
    convergence_bytes = env.settings.convergence_questions_file.read_bytes()
    second = run_setup(env.settings, tracing=env.backend, client=env.client)
    assert second.overall_dataset_name == first.overall_dataset_name
    assert second.convergence_dataset_name == first.convergence_dataset_name
    assert env.settings.overall_questions_file.read_bytes() == overall_bytes
    assert env.settings.convergence_questions_file.read_bytes() == convergence_bytes


def test_t02_backend_has_project_and_uploaded_test_sets(env: TestEnvironment) -> None:
    env.ensure_setup()
    projects = env.client.projects.list()
    assert any(_get(project, "name") == "evaluating-agent" for project in projects)

    datasets = env.client.datasets.list()
    overall_matches = [
        dataset
        for dataset in datasets
        if re.fullmatch(
            r"overall_experiment_inputs-\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}",
            str(_get(dataset, "name", "")),
        )
    ]
    convergence_matches = [
        dataset
        for dataset in datasets
        if re.fullmatch(
            r"convergence_questions-\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}",
            str(_get(dataset, "name", "")),
        )
    ]
    assert len(overall_matches) == 1
    assert len(convergence_matches) == 1

    loaded = env.client.datasets.get_dataset(dataset=_get(overall_matches[0], "id"))
    examples = list(loaded.examples)
    assert len(examples) == 7
    by_question: dict[str, dict[str, Any]] = {}
    for example in examples:
        input_mapping = _decode_mapping(_get(example, "input"))
        output_mapping = _decode_mapping(_get(example, "output"))
        assert set(input_mapping) == {"question"}
        assert set(output_mapping) == {"sql_result", "sql_generated"}
        by_question[input_mapping["question"]] = output_mapping

    assert "6200700" in by_question[O1]["sql_result"]
    assert "12" in by_question[O1]["sql_result"]
    assert "2970" in by_question[O3]["sql_result"]
    assert "64" in by_question[O3]["sql_result"]

    convergence = env.client.datasets.get_dataset(
        dataset=_get(convergence_matches[0], "id")
    )
    assert len(list(convergence.examples)) == 6


def test_t03_agent_loop_records_calls_messages_and_path(env: TestEnvironment) -> None:
    env.ensure_setup()
    record, _provider = env.run_agent(O1, "v1")

    assert [call.name for call in record.tool_calls] == [
        "lookup_sales_data",
        "analyze_sales_data",
    ]
    assert record.tool_calls[0].arguments == {"prompt": O1}
    lookup_result = record.tool_responses[0].tool_response
    assert record.tool_responses[0].tool_name == "lookup_sales_data"
    assert "6200700" in lookup_result
    assert record.tool_calls[1].arguments == {"prompt": O1, "data": lookup_result}
    assert record.final_output == FINAL_ANSWERS["O1"]
    assert [message.role for message in record.unchanged_messages] == [
        "user",
        "system",
        "assistant",
        "tool",
        "assistant",
        "tool",
        "assistant",
    ]
    assert record.path_length == 7


def test_t04_multiple_tool_calls_in_one_reply_run_in_order(env: TestEnvironment) -> None:
    env.ensure_setup()
    record, _provider = env.run_agent(TEST_ONLY_QUESTIONS["P"], "v1")

    assert [call.name for call in record.tool_calls] == [
        "lookup_sales_data",
        "analyze_sales_data",
    ]
    assistant = record.unchanged_messages[2]
    assert assistant.role == "assistant"
    assert len(assistant.tool_calls) == 2
    assert record.unchanged_messages[3].role == "tool"
    assert record.unchanged_messages[4].role == "tool"
    assert [response.tool_name for response in record.tool_responses] == [
        "lookup_sales_data",
        "analyze_sales_data",
    ]
    assert record.final_output == "Done."
    assert record.path_length == 6


def test_t05_every_tool_call_gets_exactly_one_tool_reply(env: TestEnvironment) -> None:
    env.ensure_setup()
    record, _provider = env.run_agent(O1, "v1")
    requested_ids = [
        call.id
        for message in record.unchanged_messages
        if message.role == "assistant"
        for call in message.tool_calls
    ]
    assert requested_ids
    tool_message_ids = [
        message.tool_call_id
        for message in record.unchanged_messages
        if message.role == "tool"
    ]
    for call_id in requested_ids:
        assert tool_message_ids.count(call_id) == 1


def test_t06_lookup_cleans_fences_before_executing_sql(env: TestEnvironment) -> None:
    env.ensure_setup()
    expected_sql = clean_sql(REFERENCE_SQL_BY_QUESTION[O1])
    database = SalesDatabase(env.settings)
    try:
        record, _provider = env.run_agent(O1, "v1", database=database)
        assert database.last_executed_sql == expected_sql
        assert "```" not in (database.last_executed_sql or "")
        assert not record.tool_responses[0].tool_response.startswith(
            "Error accessing data:"
        )
    finally:
        database.close()


def test_t07_lookup_errors_are_caught_and_run_continues(env: TestEnvironment) -> None:
    env.ensure_setup()
    record, _provider = env.run_agent(O2, "v2")

    assert record.tool_responses[0].tool_response.startswith("Error accessing data:")
    assert record.final_output == FINAL_ANSWERS["O2_ERROR"]
    assert record.path_length == 7


def test_t08_empty_analysis_reply_uses_generic_analysis_message(
    env: TestEnvironment,
) -> None:
    env.ensure_setup()
    record, _provider = env.run_agent(TEST_ONLY_QUESTIONS["E"], "v1")
    assert record.tool_responses[0].tool_name == "analyze_sales_data"
    assert record.tool_responses[0].tool_response == "No analysis could be generated"
    assert record.final_output == "Nothing to report."


def test_t09_visualization_returns_code_and_uses_fallback_config(
    env: TestEnvironment,
) -> None:
    env.ensure_setup()
    record, _provider = env.run_agent(O4, "v1")
    visualization = next(
        response
        for response in record.tool_responses
        if response.tool_name == "generate_visualization"
    )
    assert visualization.tool_response == "print(totals_by_store)"
    assert "```" not in visualization.tool_response
    assert record.final_output == FINAL_ANSWERS["O4"] + "\n" + "print(totals_by_store)"

    agent, provider = env.make_agent("v1")
    odd_code = agent.generate_visualization("d", "odd chart")
    assert odd_code == 'print("chart")'
    assert agent.last_visualization_config == ChartConfig(
        chart_type="line", x_axis="date", y_axis="value", title="odd chart"
    )
    chart_calls = [
        call for call in provider.chat_calls if call.purpose == "chart_code"
    ]
    assert len(chart_calls) == 1
    call_prompt = chart_calls[0].messages[-1].content
    config_text = call_prompt.split("Chart configuration: ", 1)[1].split("\n", 1)[0]
    sent_config = json.loads(config_text)
    assert sent_config == {
        "chart_type": "line",
        "x_axis": "date",
        "y_axis": "value",
        "title": "odd chart",
    }


def test_t10_step_limit_stops_loop_and_is_a_failed_run(env: TestEnvironment) -> None:
    env.ensure_setup()
    provider = ScriptedProvider()
    agent, _ = env.make_agent("v1", provider=provider)
    with pytest.raises(AgentRunError):
        agent.run(TEST_ONLY_QUESTIONS["LOOP"])
    router_calls = [call for call in provider.chat_calls if call.purpose == "router"]
    assert len(router_calls) == 10


def test_t11_ask_traces_expected_steps_in_one_new_trace(env: TestEnvironment) -> None:
    env.ensure_setup()
    before = wait_for_spans(env)
    before_trace_ids = (
        set(before["context.trace_id"].dropna().tolist())
        if "context.trace_id" in before.columns
        else set()
    )

    provider = ScriptedProvider()
    result = ask(
        env.settings,
        O1,
        version="v1",
        provider_factory=lambda: provider,
        tracing=env.backend,
    )
    assert result.text == FINAL_ANSWERS["O1"]

    def complete_trace(frame: Any) -> bool:
        ids = set(frame["context.trace_id"].dropna().tolist()) - before_trace_ids
        if len(ids) != 1:
            return False
        rows = frame[frame["context.trace_id"] == next(iter(ids))]
        span_names = rows["name"].tolist()
        return (
            span_names.count("AgentRun") == 1
            and span_names.count("router_call") == 3
            and span_names.count("lookup_sales_data") == 1
            and span_names.count("analyze_sales_data") == 1
            and span_names.count("execute_sql_query") == 1
            and int((rows["span_kind"] == "LLM").sum()) >= 5
        )

    after = wait_for_spans(env, complete_trace)
    new_trace_ids = set(after["context.trace_id"].dropna().tolist()) - before_trace_ids
    assert len(new_trace_ids) == 1
    trace_id = next(iter(new_trace_ids))
    trace_spans = after[after["context.trace_id"] == trace_id]
    names = trace_spans["name"].tolist()

    assert names.count("AgentRun") == 1
    assert names.count("router_call") == 3
    assert names.count("lookup_sales_data") == 1
    assert names.count("analyze_sales_data") == 1
    assert names.count("execute_sql_query") == 1
    llm_spans = trace_spans[trace_spans["span_kind"] == "LLM"]
    assert len(llm_spans) >= 5
    assert (llm_spans["name"] == "model_call.router").sum() == 3
    assert (llm_spans["name"] == "model_call.sql_generation").sum() == 1
    assert (llm_spans["name"] == "model_call.analysis").sum() == 1

    lookup_row = trace_spans[trace_spans["name"] == "lookup_sales_data"].iloc[0]
    sql_row = trace_spans[trace_spans["name"] == "execute_sql_query"].iloc[0]
    assert sql_row["parent_id"] == lookup_row["context.span_id"]
    assert sql_row["attributes.input.value"] == clean_sql(REFERENCE_SQL_BY_QUESTION[O1])


def test_t12_judge_prompts_are_not_in_agent_traces_or_run_records(
    env: TestEnvironment,
) -> None:
    _outcome, provider = env.ensure_evaluated("v1")
    judge_prompts = {
        call.request.prompt
        for call in provider.judge_calls
        if call.request.kind in {"tool_call", "clarity"}
    }
    assert judge_prompts

    spans = wait_for_spans(env)
    for column in spans.columns:
        for value in spans[column].tolist():
            if not isinstance(value, str):
                continue
            for prompt in judge_prompts:
                assert prompt not in value

    for dataset_key, experiment_name in (
        ("overall", "Overall Experiment v1"),
        ("convergence", "Convergence Eval v1"),
    ):
        ran = _ran_experiment(env, dataset_key, experiment_name)
        for run in ran["task_runs"]:
            output = _get(run, "output")
            output_strings = _all_strings(output)
            for text in output_strings:
                for prompt in judge_prompts:
                    assert prompt not in text
            if isinstance(output, dict) and output.get("question") == O1:
                assert output.get("path_length") == 7


def test_t13_judges_store_labels_and_explanations(env: TestEnvironment) -> None:
    env.ensure_evaluated("v1")
    ran = _ran_experiment(env, "overall", "Overall Experiment v1")

    datasets = json.loads(env.settings.state_file.read_text(encoding="utf-8"))["datasets"]
    overall_dataset = env.client.datasets.get_dataset(dataset=datasets["overall"]["id"])
    question_by_example: dict[str, str] = {}
    for example in overall_dataset.examples:
        example_id = _get(example, "node_id") or _get(example, "id")
        question_by_example[str(example_id)] = _decode_mapping(
            _get(example, "input")
        ).get("question", "")

    o2_run_ids = {
        str(_get(run, "id"))
        for run in ran["task_runs"]
        if question_by_example.get(str(_get(run, "dataset_example_id"))) == O2
    }
    assert len(o2_run_ids) == 1
    o2_run_id = next(iter(o2_run_ids))
    label_sets = {
        "function_calling_eval": set(JUDGE_LABELS[TOOL_CALL_JUDGE.kind]),
        "evaluate_clarity": set(JUDGE_LABELS[CLARITY_JUDGE.kind]),
        "evaluate_entity_correctness": set(JUDGE_LABELS[ENTITY_JUDGE.kind]),
    }

    def base_evaluator_name(name: str) -> str | None:
        for base in label_sets:
            if name == base or name.startswith(f"{base}-"):
                return base
        return None

    o2_call_evals = [
        evaluation
        for evaluation in ran["evaluation_runs"]
        if str(_get(evaluation, "experiment_run_id")) == o2_run_id
        and base_evaluator_name(str(_get(evaluation, "name"))) == FUNCTION_CALLING_EVAL
    ]
    assert len(o2_call_evals) == 2
    assert [evaluation.result["label"] for evaluation in o2_call_evals] == [
        "correct",
        "correct",
    ]
    assert all(evaluation.result["score"] == 1 for evaluation in o2_call_evals)

    judged = [
        evaluation
        for evaluation in ran["evaluation_runs"]
        if base_evaluator_name(str(_get(evaluation, "name"))) in label_sets
    ]
    assert judged
    for evaluation in judged:
        result = evaluation.result
        assert result is not None
        base_name = base_evaluator_name(str(_get(evaluation, "name")))
        assert base_name is not None
        assert result.get("label") in label_sets[base_name]
        assert result.get("explanation") == "Scripted reason."

    assert parse_judge_reply("maybe", TOOL_CALL_JUDGE).score == 0
    assert parse_judge_reply("maybe", CLARITY_JUDGE).score == 0
    assert parse_judge_reply("maybe", ENTITY_JUDGE).score == 0
    assert score_judge_reply("maybe", TOOL_CALL_JUDGE) == 0

    definitions = [
        ToolDefinition(
            name="lookup_sales_data",
            description="Look up data",
            parameters={"type": "object", "properties": {}, "required": []},
        )
    ]
    judge_requests = [
        JudgeRequest(
            kind="tool_call",
            prompt="",
            question=O1,
            tool_call=ToolCallRecord(name="lookup_sales_data", arguments={"prompt": O1}),
            tool_definitions=definitions,
        ),
        JudgeRequest(kind="clarity", prompt="", question=O1, final_output="answer"),
        JudgeRequest(kind="entity", prompt="", question=O1, final_output="answer"),
    ]
    labels_for_request = {
        "tool_call": TOOL_CALL_JUDGE,
        "clarity": CLARITY_JUDGE,
        "entity": ENTITY_JUDGE,
    }
    for request in judge_requests:
        prompt = build_judge_prompt(request)
        spec = labels_for_request[request.kind]
        assert spec.positive_label in prompt.lower()
        assert spec.negative_label in prompt.lower()
        assert "one word" in prompt.lower()


def test_t14_function_calling_eval_mean_and_hello(env: TestEnvironment) -> None:
    outcome, _provider = env.ensure_evaluated("v1")
    results = load_results(env.settings, "v1")
    assert results.overall.means[FUNCTION_CALLING_EVAL] == pytest.approx(6.5 / 7)
    assert _overall_case(results, O5).scores[FUNCTION_CALLING_EVAL] == pytest.approx(0.5)
    assert _overall_case(results, O1).scores[FUNCTION_CALLING_EVAL] == pytest.approx(1.0)

    record, _ = env.run_agent(TEST_ONLY_QUESTIONS["HELLO"], "v1")
    agent, _ = env.make_agent("v1")
    evaluators = OverallEvaluators(env.settings, ScriptedProvider(), agent.tools)
    scores = evaluate_overall_record(
        evaluators, question=TEST_ONLY_QUESTIONS["HELLO"], sql_result=None, record=record
    )
    assert scores[FUNCTION_CALLING_EVAL] == pytest.approx(0.0)
    assert outcome.results.version == results.version


def test_t15_sql_result_eval_means_and_no_response_rule(env: TestEnvironment) -> None:
    env.ensure_evaluated("v1")
    results = load_results(env.settings, "v1")
    assert results.overall.means["evaluate_sql_result"] == pytest.approx(6 / 7)
    assert _overall_case(results, O1).scores["evaluate_sql_result"] == pytest.approx(1.0)
    assert _overall_case(results, O4).scores["evaluate_sql_result"] == pytest.approx(1.0)
    assert _overall_case(results, O5).scores["evaluate_sql_result"] == pytest.approx(1.0)
    assert _overall_case(results, O3).scores["evaluate_sql_result"] == pytest.approx(0.0)

    record = RunRecord(
        question="q",
        tool_calls=[],
        tool_responses=[],
        final_output="answer",
        unchanged_messages=[
            StoredMessage(role="user", content="q"),
            StoredMessage(role="assistant", content="answer"),
        ],
        path_length=2,
    )
    assert score_sql_result(record, "123") == pytest.approx(1.0)


def test_t16_clarity_and_entity_scores_match_expected(env: TestEnvironment) -> None:
    env.ensure_evaluated("v1")
    results = load_results(env.settings, "v1")
    assert results.overall.means["evaluate_clarity"] == pytest.approx(6 / 7)
    assert results.overall.means["evaluate_entity_correctness"] == pytest.approx(6 / 7)
    assert _overall_case(results, O7).scores["evaluate_clarity"] == pytest.approx(0.0)
    assert _overall_case(results, O6).scores[
        "evaluate_entity_correctness"
    ] == pytest.approx(0.0)
    for case in results.overall.cases:
        if case.question != O7:
            assert case.scores["evaluate_clarity"] == pytest.approx(1.0)
        if case.question != O6:
            assert case.scores["evaluate_entity_correctness"] == pytest.approx(1.0)


def test_t17_code_is_runnable_scores_and_missing_record(env: TestEnvironment) -> None:
    env.ensure_evaluated("v1")
    results = load_results(env.settings, "v1")
    assert results.overall.means["code_is_runnable"] == pytest.approx(6 / 7)
    assert _overall_case(results, O4).scores["code_is_runnable"] == pytest.approx(0.0)
    assert _overall_case(results, O7).scores["code_is_runnable"] == pytest.approx(1.0)
    assert _overall_case(results, O1).scores["code_is_runnable"] == pytest.approx(1.0)

    agent, _ = env.make_agent("v1")
    evaluators = OverallEvaluators(env.settings, ScriptedProvider(), agent.tools)
    assert evaluators.code_is_runnable(output=None)["score"] == pytest.approx(0.0)
    assert score_code_is_runnable(None, 2) == pytest.approx(0.0)


def test_t18_code_sandbox_timeout_escape_and_recovery(env: TestEnvironment) -> None:
    env.ensure_setup()
    timeout = 2
    start = time.monotonic()
    loop_score = score_code_is_runnable(
        _make_record_with_visualization("while True:\n    pass\n"), timeout
    )
    elapsed = time.monotonic() - start
    assert loop_score == pytest.approx(0.0)
    assert elapsed < 10

    escape_code = "from pathlib import Path\nPath('escape.txt').write_text('x')\n"
    assert score_code_is_runnable(_make_record_with_visualization(escape_code), timeout) == pytest.approx(1.0)
    assert not (env.root / "escape.txt").exists()
    assert not (Path.cwd() / "escape.txt").exists()

    o7_record, _ = env.run_agent(O7, "v1")
    assert score_code_is_runnable(o7_record, timeout) == pytest.approx(1.0)


def test_t19_path_experiment_and_convergence_scores(env: TestEnvironment) -> None:
    env.ensure_evaluated("v1")
    results = load_results(env.settings, "v1")
    assert results.path.experiment_name == "Convergence Eval v1"
    assert results.path.optimal_path_length == 5
    assert results.path.mean == pytest.approx((4 + 5 / 7) / 6)

    expected_lengths = [5, 5, 5, 5, 7, None]
    expected_scores = [1.0, 1.0, 1.0, 1.0, 5 / 7, 0.0]
    for question, length, score in zip(
        SIMILAR_QUESTION_TEXTS, expected_lengths, expected_scores
    ):
        case = _path_case(results, question)
        assert case.path_length == length
        assert case.failed is (length is None)
        assert case.score == pytest.approx(score)

    ran = _ran_experiment(env, "convergence", "Convergence Eval v1")
    assert len(ran["task_runs"]) == 6


def test_t20_both_versions_use_same_sets_and_v2_prompt_changes_sql(
    env: TestEnvironment,
) -> None:
    v1_outcome, _v1_provider = env.ensure_evaluated("v1")
    v2_outcome, v2_provider = env.ensure_evaluated("v2")
    v1 = load_results(env.settings, "v1")
    v2 = load_results(env.settings, "v2")
    overall_questions = [question for _, question, _ in OVERALL_QUESTIONS]
    for results in (v1, v2):
        assert [case.question for case in results.overall.cases] == overall_questions
        assert [case.question for case in results.path.cases] == SIMILAR_QUESTION_TEXTS

    overall_names = {
        _get(experiment, "name")
        for experiment in env.client.experiments.list(
            dataset_id=json.loads(env.settings.state_file.read_text(encoding="utf-8"))[
                "datasets"
            ]["overall"]["id"]
        )
    }
    convergence_names = {
        _get(experiment, "name")
        for experiment in env.client.experiments.list(
            dataset_id=json.loads(env.settings.state_file.read_text(encoding="utf-8"))[
                "datasets"
            ]["convergence"]["id"]
        )
    }
    assert {"Overall Experiment v1", "Overall Experiment v2"} <= overall_names
    assert {"Convergence Eval v1", "Convergence Eval v2"} <= convergence_names

    sql_calls = [
        call for call in v2_provider.chat_calls if call.purpose == "sql_generation"
    ]
    assert sql_calls
    for call in sql_calls:
        assert "Think before you respond." in call.messages[-1].content

    assert v2.overall.means["evaluate_sql_result"] == pytest.approx(5 / 7)
    for question in (O2, O3):
        assert _overall_case(v2, question).scores["evaluate_sql_result"] == pytest.approx(
            0.0
        )
    assert v1_outcome.results.version == "v1"
    assert v2_outcome.results.version == "v2"


def test_t21_compare_prints_ordered_two_row_table(
    env: TestEnvironment, capsys: pytest.CaptureFixture[str]
) -> None:
    env.ensure_evaluated("v1")
    env.ensure_evaluated("v2")
    capsys.readouterr()
    exit_code = cli_main(["compare"], settings=env.settings)
    captured = capsys.readouterr()
    assert exit_code == 0
    lines = [line for line in captured.out.splitlines() if line.strip()]
    header = lines[0].split()
    assert header == COMPARE_COLUMNS
    rows = [dict(zip(header, line.split())) for line in lines[2:]]
    assert rows == [
        {
            "version": "v1",
            "function_calling_eval": "0.93",
            "evaluate_sql_result": "0.86",
            "evaluate_clarity": "0.86",
            "evaluate_entity_correctness": "0.86",
            "code_is_runnable": "0.86",
            "convergence": "0.79",
            "optimal_path_length": "5",
            "failed_runs": "1",
        },
        {
            "version": "v2",
            "function_calling_eval": "0.93",
            "evaluate_sql_result": "0.71",
            "evaluate_clarity": "0.86",
            "evaluate_entity_correctness": "0.86",
            "code_is_runnable": "0.86",
            "convergence": "0.79",
            "optimal_path_length": "5",
            "failed_runs": "1",
        },
    ]

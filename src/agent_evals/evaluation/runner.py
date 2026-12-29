from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from agent_evals.agent.agent import SalesAgent
from agent_evals.agent.prompts import tool_definitions
from agent_evals.agent.versions import load_version
from agent_evals.config import Settings
from agent_evals.domain.models import (
    AgentConfig,
    OverallCaseResult,
    OverallResult,
    PathCaseResult,
    PathResult,
    ResultsFile,
    RunRecord,
)
from agent_evals.errors import WorkspaceError
from agent_evals.evaluation.evaluators import (
    CONVERGENCE_EVAL,
    OVERALL_EVALUATOR_NAMES,
    OverallEvaluators,
    compute_path_summary,
    record_from_output,
)
from agent_evals.evaluation.results import write_results
from agent_evals.evaluation.state import read_state, remember_evaluation
from agent_evals.providers.base import ModelProvider
from agent_evals.providers.openai_provider import OpenAIProvider
from agent_evals.tracing.backend import TracingBackend, phoenix_client

ProviderFactory = Callable[[], ModelProvider]
EXPERIMENT_TIMEOUT_SECONDS = 300

OVERALL_EXPERIMENT_PREFIX = "Overall Experiment"
PATH_EXPERIMENT_PREFIX = "Convergence Eval"


@dataclass(frozen=True)
class AskResult:
    record: RunRecord
    text: str


@dataclass(frozen=True)
class EvaluationOutcome:
    results: ResultsFile
    results_file: Path


def _make_provider(settings: Settings, factory: ProviderFactory | None) -> ModelProvider:
    if factory is not None:
        return factory()
    return OpenAIProvider(settings)


def _example_global_id(example: dict[str, Any]) -> str:
    return example.get("node_id") or example["id"]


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


def _example_question(example: dict[str, Any]) -> str:
    payload = _decode_mapping(example.get("input"))
    question = payload.get("question")
    if isinstance(question, str):
        return question
    raise WorkspaceError(f"dataset example has no question: {example.get('id')!r}")


def _example_question_and_expected(
    example: dict[str, Any],
) -> tuple[str, dict[str, Any]]:
    question = _example_question(example)
    expected = _decode_mapping(example.get("output"))
    return question, expected


def _field(obj: Any, name: str) -> Any:
    if isinstance(obj, dict):
        return obj.get(name)
    return getattr(obj, name, None)


def _score_from_result(result: Any) -> float | None:
    if isinstance(result, dict):
        score = result.get("score")
        if score is not None:
            return float(score)
    return None


def _aggregate_scores(
    evaluation_runs: list[Any], run_id: str, evaluator_name: str
) -> float:
    values: list[float] = []
    for evaluation in evaluation_runs:
        if _field(evaluation, "experiment_run_id") != run_id:
            continue
        evaluation_name = _field(evaluation, "name")
        if evaluation_name != evaluator_name and not (
            isinstance(evaluation_name, str)
            and evaluation_name.startswith(f"{evaluator_name}-")
        ):
            continue
        score = _score_from_result(_field(evaluation, "result"))
        if score is None:
            score = 0.0
        values.append(score)
    if not values:
        return 0.0
    return sum(values) / len(values)


def _task_for_agent(agent: SalesAgent) -> Callable[..., dict[str, Any] | None]:
    def run_agent_task(input: Any) -> dict[str, Any] | None:
        question = ""
        if isinstance(input, dict):
            question = str(input.get("question", ""))
        try:
            record = agent.run(question)
        except Exception:
            return None
        return record.model_dump(mode="json")

    run_agent_task.__name__ = "run_agent_task"
    return run_agent_task


def _require_datasets(settings: Settings) -> dict[str, Any]:
    state = read_state(settings, allow_missing=False)
    datasets = state.get("datasets")
    if not isinstance(datasets, dict):
        raise WorkspaceError("setup state has no datasets. Run setup first.")
    for key in ("overall", "convergence"):
        entry = datasets.get(key)
        if not isinstance(entry, dict) or not entry.get("id"):
            raise WorkspaceError(
                f"setup state has no uploaded {key} dataset. Run setup first."
            )
    return datasets


def _load_dataset(client: Any, entry: dict[str, Any], key: str) -> Any:
    try:
        return client.datasets.get_dataset(dataset=entry["id"])
    except Exception as exc:
        raise WorkspaceError(
            f"the uploaded {key} dataset {entry.get('name')!r} ({entry.get('id')!r}) "
            f"could not be loaded from Phoenix: {exc}. Run setup again."
        ) from exc


def ask(
    settings: Settings,
    question: str,
    *,
    version: str = "v1",
    provider_factory: ProviderFactory | None = None,
    tracing: TracingBackend | None = None,
) -> AskResult:
    config: AgentConfig = load_version(settings, version)
    provider = _make_provider(settings, provider_factory)
    owns_tracing = tracing is None
    backend = tracing or TracingBackend(settings)
    try:
        backend.ensure_server()
        agent = SalesAgent(
            settings=settings,
            config=config,
            provider=provider,
            tracing=backend,
        )
        record = agent.run(question)
        backend.flush()
        return AskResult(record=record, text=record.final_output)
    finally:
        if owns_tracing:
            backend.shutdown()


def evaluate_version(
    settings: Settings,
    version: str,
    *,
    provider_factory: ProviderFactory | None = None,
    tracing: TracingBackend | None = None,
    client: Any | None = None,
) -> EvaluationOutcome:
    config: AgentConfig = load_version(settings, version)
    datasets = _require_datasets(settings)
    provider = _make_provider(settings, provider_factory)

    owns_tracing = tracing is None
    backend = tracing or TracingBackend(settings)
    try:
        backend.ensure_server()
        if client is None:
            client = phoenix_client(settings)

        overall_dataset = _load_dataset(client, datasets["overall"], "overall")
        convergence_dataset = _load_dataset(
            client, datasets["convergence"], "convergence"
        )

        definitions = tool_definitions(config.tool_descriptions)
        evaluators = OverallEvaluators(settings, provider, definitions)
        agent = SalesAgent(
            settings=settings,
            config=config,
            provider=provider,
            tracing=backend,
        )
        task = _task_for_agent(agent)

        overall_experiment_name = f"{OVERALL_EXPERIMENT_PREFIX} {version}"
        ran_overall = client.experiments.run_experiment(
            dataset=overall_dataset,
            task=task,
            experiment_name=overall_experiment_name,
            print_summary=False,
            timeout=EXPERIMENT_TIMEOUT_SECONDS,
            repetitions=settings.repetitions_per_version,
            retries=0,
        )
        overall_evaluated = client.experiments.evaluate_experiment(
            experiment=ran_overall,
            evaluators=evaluators.as_mapping(),
            print_summary=False,
            timeout=EXPERIMENT_TIMEOUT_SECONDS,
            retries=0,
        )
        overall_result = _build_overall_result(
            overall_dataset,
            overall_evaluated,
            experiment_name=overall_experiment_name,
        )

        path_experiment_name = f"{PATH_EXPERIMENT_PREFIX} {version}"
        ran_path = client.experiments.run_experiment(
            dataset=convergence_dataset,
            task=task,
            experiment_name=path_experiment_name,
            print_summary=False,
            timeout=EXPERIMENT_TIMEOUT_SECONDS,
            repetitions=settings.repetitions_per_version,
            retries=0,
        )
        path_outputs = _ordered_outputs(convergence_dataset, ran_path)
        path_summary = compute_path_summary(path_outputs)
        optimal_path_length = path_summary.optimal_path_length

        def convergence_eval(output: Any) -> dict[str, Any]:
            record = record_from_output(output)
            if record is None:
                return {
                    "name": CONVERGENCE_EVAL,
                    "score": 0.0,
                    "label": "failed",
                    "explanation": "Failed run; excluded from the optimal path length.",
                }
            if optimal_path_length <= 0:
                score = 0.0
                label = "no-completed-runs"
            else:
                score = optimal_path_length / record.path_length
                label = f"{optimal_path_length}/{record.path_length}"
            return {
                "name": CONVERGENCE_EVAL,
                "score": score,
                "label": label,
            }

        client.experiments.evaluate_experiment(
            experiment=ran_path,
            evaluators={CONVERGENCE_EVAL: convergence_eval},
            print_summary=False,
            timeout=EXPERIMENT_TIMEOUT_SECONDS,
            retries=0,
        )

        path_result = PathResult(
            experiment_name=path_experiment_name,
            optimal_path_length=optimal_path_length,
            cases=[
                PathCaseResult(
                    question=case["question"],
                    path_length=case["path_length"],
                    failed=case["failed"],
                    score=case["score"],
                )
                for case in path_summary.cases
            ],
            mean=path_summary.mean,
        )
        results = ResultsFile(
            version=version,
            evaluated_at=datetime.now(timezone.utc).isoformat(),
            overall=overall_result,
            path=path_result,
        )
        results_path = write_results(settings, results)
        remember_evaluation(settings, version)
        backend.flush()
        return EvaluationOutcome(results=results, results_file=results_path)
    finally:
        if owns_tracing:
            backend.shutdown()


def _ordered_outputs(dataset: Any, ran_experiment: dict[str, Any]) -> list[tuple[str, Any]]:
    runs_by_example: dict[str, dict[str, Any]] = {}
    for run in ran_experiment["task_runs"]:
        example_id = run.get("dataset_example_id")
        if isinstance(example_id, str) and example_id not in runs_by_example:
            runs_by_example[example_id] = run
    outputs: list[tuple[str, Any]] = []
    for example in dataset.examples:
        question = _example_question(example)
        run = runs_by_example.get(_example_global_id(example))
        if run is None or run.get("error"):
            outputs.append((question, None))
        else:
            outputs.append((question, run.get("output")))
    return outputs


def _ordered_runs(dataset: Any, ran_experiment: dict[str, Any]) -> list[dict[str, Any] | None]:
    runs_by_example: dict[str, dict[str, Any]] = {}
    for run in ran_experiment["task_runs"]:
        example_id = run.get("dataset_example_id")
        if isinstance(example_id, str) and example_id not in runs_by_example:
            runs_by_example[example_id] = run
    ordered: list[dict[str, Any] | None] = []
    for example in dataset.examples:
        ordered.append(runs_by_example.get(_example_global_id(example)))
    return ordered


def _build_overall_result(
    dataset: Any,
    ran_experiment: dict[str, Any],
    *,
    experiment_name: str,
) -> OverallResult:
    examples = list(dataset.examples)
    ordered_runs = _ordered_runs(dataset, ran_experiment)
    evaluation_runs = list(ran_experiment.get("evaluation_runs", []))
    cases: list[OverallCaseResult] = []
    for example, run in zip(examples, ordered_runs):
        question, _expected = _example_question_and_expected(example)
        if run is None or run.get("error"):
            failed = True
            run_id = ""
        else:
            failed = record_from_output(run.get("output")) is None
            run_id = str(run.get("id", ""))
        scores: dict[str, float] = {}
        for evaluator_name in OVERALL_EVALUATOR_NAMES:
            if failed or not run_id:
                scores[evaluator_name] = 0.0
            else:
                scores[evaluator_name] = _aggregate_scores(
                    evaluation_runs, run_id, evaluator_name
                )
        cases.append(
            OverallCaseResult(question=question, scores=scores, failed=failed)
        )
    means: dict[str, float] = {}
    for evaluator_name in OVERALL_EVALUATOR_NAMES:
        if cases:
            means[evaluator_name] = sum(
                case.scores[evaluator_name] for case in cases
            ) / len(cases)
        else:
            means[evaluator_name] = 0.0
    return OverallResult(experiment_name=experiment_name, cases=cases, means=means)

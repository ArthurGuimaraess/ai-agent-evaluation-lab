from __future__ import annotations

from typing import Sequence

from agent_evals.config import Settings
from agent_evals.domain.models import ResultsFile
from agent_evals.errors import WorkspaceError
from agent_evals.evaluation.results import load_results
from agent_evals.evaluation.state import read_state

COMPARE_COLUMNS = [
    "version",
    "function_calling_eval",
    "evaluate_sql_result",
    "evaluate_clarity",
    "evaluate_entity_correctness",
    "code_is_runnable",
    "convergence",
    "optimal_path_length",
    "failed_runs",
]


def evaluation_order(settings: Settings) -> list[str]:
    state = read_state(settings, allow_missing=True)
    order = state.get("evaluation_order")
    if isinstance(order, list):
        versions = [item for item in order if isinstance(item, str)]
    else:
        versions = []
    return versions


def collect_results(settings: Settings) -> list[ResultsFile]:
    versions = evaluation_order(settings)
    if not versions:
        raise WorkspaceError(
            f"no evaluated versions found in {settings.state_file}. Run `evaluate --version <name>` first."
        )
    collected: list[ResultsFile] = []
    for version in versions:
        path = settings.results_dir / f"{version}.json"
        if path.exists():
            collected.append(load_results(settings, version))
    if not collected:
        raise WorkspaceError(
            f"no results files found in {settings.results_dir}. Run `evaluate --version <name>` first."
        )
    return collected


def failed_run_count(results: ResultsFile) -> int:
    return sum(1 for case in results.overall.cases if case.failed) + sum(
        1 for case in results.path.cases if case.failed
    )


def build_rows(results_list: Sequence[ResultsFile]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for results in results_list:
        rows.append(
            {
                "version": results.version,
                "function_calling_eval": f"{results.overall.means['function_calling_eval']:.2f}",
                "evaluate_sql_result": f"{results.overall.means['evaluate_sql_result']:.2f}",
                "evaluate_clarity": f"{results.overall.means['evaluate_clarity']:.2f}",
                "evaluate_entity_correctness": f"{results.overall.means['evaluate_entity_correctness']:.2f}",
                "code_is_runnable": f"{results.overall.means['code_is_runnable']:.2f}",
                "convergence": f"{results.path.mean:.2f}",
                "optimal_path_length": str(results.path.optimal_path_length),
                "failed_runs": str(failed_run_count(results)),
            }
        )
    return rows


def format_table(rows: Sequence[dict[str, str]]) -> str:
    widths = {
        column: max(len(column), *(len(row[column]) for row in rows))
        for column in COMPARE_COLUMNS
    }
    header = "  ".join(column.ljust(widths[column]) for column in COMPARE_COLUMNS)
    separator = "  ".join("-" * widths[column] for column in COMPARE_COLUMNS)
    body = [
        "  ".join(row[column].ljust(widths[column]) for column in COMPARE_COLUMNS)
        for row in rows
    ]
    return "\n".join([header, separator, *body])


def render_comparison(settings: Settings) -> str:
    return format_table(build_rows(collect_results(settings)))

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from agent_evals.agent.versions import write_default_versions
from agent_evals.config import Settings
from agent_evals.data.datasets import (
    load_overall_cases,
    load_similar_cases,
    write_sample_data_if_missing,
    write_test_sets_if_missing,
)
from agent_evals.evaluation.state import read_state, write_state
from agent_evals.tracing.backend import TracingBackend, phoenix_client

PROJECT_DESCRIPTION = "Evaluation lab for a tool-using sales-data assistant"
OVERALL_DATASET_PREFIX = "overall_experiment_inputs"
CONVERGENCE_DATASET_PREFIX = "convergence_questions"


@dataclass(frozen=True)
class SetupSummary:
    overall_dataset_name: str
    convergence_dataset_name: str
    state_file: Path
    results_dir: Path


def _dataset_exists(client: Any, dataset_id: Any) -> bool:
    if not isinstance(dataset_id, str) or not dataset_id:
        return False
    try:
        client.datasets.get_dataset(dataset=dataset_id)
        return True
    except Exception:
        return False


def _ensure_project(client: Any, project_name: str) -> None:
    projects = client.projects.list()
    if any(project.get("name") == project_name for project in projects):
        return
    client.projects.create(name=project_name, description=PROJECT_DESCRIPTION)


def _upload_overall(client: Any, name: str, settings: Settings) -> dict[str, str]:
    cases = load_overall_cases(settings)
    dataset = client.datasets.create_dataset(
        name=name,
        inputs=[{"question": case.question} for case in cases],
        outputs=[
            {"sql_result": case.sql_result, "sql_generated": case.sql_generated}
            for case in cases
        ],
    )
    return {"name": dataset.name, "id": dataset.id}


def _upload_convergence(client: Any, name: str, settings: Settings) -> dict[str, str]:
    cases = load_similar_cases(settings)
    dataset = client.datasets.create_dataset(
        name=name,
        inputs=[{"question": case.question} for case in cases],
    )
    return {"name": dataset.name, "id": dataset.id}


def run_setup(
    settings: Settings,
    *,
    tracing: TracingBackend | None = None,
    client: Any | None = None,
) -> SetupSummary:
    write_sample_data_if_missing(settings)
    write_test_sets_if_missing(settings)
    write_default_versions(settings)
    settings.results_dir.mkdir(parents=True, exist_ok=True)

    backend = tracing or TracingBackend(settings)
    backend.ensure_server()
    if client is None:
        client = phoenix_client(settings)

    _ensure_project(client, settings.project_name)

    state = read_state(settings, allow_missing=True)
    datasets = state.get("datasets")
    if not isinstance(datasets, dict):
        datasets = {}
    state["project_name"] = settings.project_name

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    overall_entry = datasets.get("overall")
    if not isinstance(overall_entry, dict) or not _dataset_exists(client, overall_entry.get("id")):
        overall_entry = _upload_overall(
            client, f"{OVERALL_DATASET_PREFIX}-{timestamp}", settings
        )
    convergence_entry = datasets.get("convergence")
    if not isinstance(convergence_entry, dict) or not _dataset_exists(
        client, convergence_entry.get("id")
    ):
        convergence_entry = _upload_convergence(
            client, f"{CONVERGENCE_DATASET_PREFIX}-{timestamp}", settings
        )

    datasets["overall"] = overall_entry
    datasets["convergence"] = convergence_entry
    state["datasets"] = datasets
    order = state.get("evaluation_order")
    if not isinstance(order, list):
        state["evaluation_order"] = []
    write_state(settings, state)

    return SetupSummary(
        overall_dataset_name=overall_entry["name"],
        convergence_dataset_name=convergence_entry["name"],
        state_file=settings.state_file,
        results_dir=settings.results_dir,
    )

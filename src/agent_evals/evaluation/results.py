from __future__ import annotations

from pathlib import Path

from agent_evals.config import Settings
from agent_evals.domain.models import ResultsFile
from agent_evals.errors import WorkspaceError


def result_path(settings: Settings, version: str) -> Path:
    return settings.results_dir / f"{version}.json"


def write_results(settings: Settings, results: ResultsFile) -> Path:
    path = result_path(settings, results.version)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(results.model_dump_json(indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def load_results_file(path: Path) -> ResultsFile:
    if not path.exists():
        raise WorkspaceError(f"results file not found: {path}")
    try:
        return ResultsFile.model_validate_json(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise WorkspaceError(f"invalid results file {path}: {exc}") from exc


def load_results(settings: Settings, version: str) -> ResultsFile:
    return load_results_file(result_path(settings, version))

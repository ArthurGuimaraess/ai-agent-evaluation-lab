from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from agent_evals.config import Settings
from agent_evals.errors import WorkspaceError


def read_state(settings: Settings, *, allow_missing: bool = True) -> dict[str, Any]:
    path = settings.state_file
    if not path.exists():
        if allow_missing:
            return {}
        raise WorkspaceError(f"state file not found: {path}. Run setup first.")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        raise WorkspaceError(f"invalid state file {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise WorkspaceError(f"invalid state file {path}: expected a JSON object")
    return data


def write_state(settings: Settings, state: dict[str, Any]) -> None:
    path = settings.state_file
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(
        json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    tmp.replace(path)


def remember_evaluation(settings: Settings, version: str) -> None:
    state = read_state(settings, allow_missing=False)
    order = state.get("evaluation_order")
    if not isinstance(order, list):
        order = []
    if version not in order:
        order.append(version)
    state["evaluation_order"] = order
    write_state(settings, state)

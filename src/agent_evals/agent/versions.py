from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from agent_evals.config import Settings
from agent_evals.domain.models import AgentConfig, VersionConfig, VersionOverrides
from agent_evals.errors import VersionError


def resolve_version(settings: Settings, version: VersionConfig) -> AgentConfig:
    overrides = version.overrides
    tool_descriptions = dict(settings.tool_descriptions)
    if overrides.tool_descriptions is not None:
        unknown = sorted(set(overrides.tool_descriptions) - set(tool_descriptions))
        if unknown:
            raise VersionError(
                f"unknown tool name(s) in version {version.name!r}: {', '.join(unknown)}"
            )
        tool_descriptions.update(overrides.tool_descriptions)
    return AgentConfig(
        name=version.name,
        system_prompt=(
            overrides.system_prompt
            if overrides.system_prompt is not None
            else settings.system_prompt
        ),
        sql_generation_prompt=(
            overrides.sql_generation_prompt
            if overrides.sql_generation_prompt is not None
            else settings.sql_generation_prompt
        ),
        tool_descriptions=tool_descriptions,
        agent_model=overrides.agent_model if overrides.agent_model is not None else settings.agent_model,
    )


def load_version(settings: Settings, name: str) -> AgentConfig:
    if not name or "/" in name or "\\" in name or ".." in name:
        raise VersionError(f"invalid version name: {name!r}")
    path = settings.versions_dir / f"{name}.json"
    if not path.exists():
        raise VersionError(f"version file not found: {path}")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        version = VersionConfig.model_validate(raw)
    except (json.JSONDecodeError, ValidationError, OSError) as exc:
        raise VersionError(f"invalid version file {path}: {exc}") from exc
    if version.name != name:
        raise VersionError(
            f"version file {path} declares name {version.name!r}, expected {name!r}"
        )
    return resolve_version(settings, version)


def write_default_versions(settings: Settings) -> None:
    settings.versions_dir.mkdir(parents=True, exist_ok=True)
    v1_path = settings.versions_dir / "v1.json"
    v2_path = settings.versions_dir / "v2.json"
    if not v1_path.exists():
        v1 = VersionConfig(name="v1")
        v1_path.write_text(
            json.dumps(v1.model_dump(mode="json", exclude_none=True), indent=2) + "\n",
            encoding="utf-8",
        )
    if not v2_path.exists():
        v2 = VersionConfig(
            name="v2",
            overrides=VersionOverrides(
                sql_generation_prompt=settings.sql_generation_prompt + "\nThink before you respond."
            ),
        )
        v2_path.write_text(
            json.dumps(v2.model_dump(mode="json", exclude_none=True), indent=2) + "\n",
            encoding="utf-8",
        )


def read_version_overrides(path: Path) -> VersionConfig:
    try:
        return VersionConfig.model_validate(json.loads(path.read_text(encoding="utf-8")))
    except (json.JSONDecodeError, ValidationError, OSError) as exc:
        raise VersionError(f"invalid version file {path}: {exc}") from exc

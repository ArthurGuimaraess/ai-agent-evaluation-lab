from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from dotenv import load_dotenv

PROJECT_NAME = "evaluating-agent"
AGENT_MODEL = "gpt-4o-mini"
JUDGE_MODEL = "gpt-4o"
TABLE_NAME = "sales"
MAX_ROUTER_CALLS = 10
CODE_RUN_TIMEOUT_SECONDS = 30
REPETITIONS_PER_VERSION = 1
DISPLAYED_DECIMALS = 2

SYSTEM_PROMPT = (
    "You are a helpful assistant that can answer questions about the store sales dataset."
)
SQL_GENERATION_PROMPT = (
    "Generate an SQL query based on a prompt. Do not reply with anything besides the SQL query."
)
DEFAULT_TOOL_DESCRIPTIONS: dict[str, str] = {
    "lookup_sales_data": "Look up data from the store sales dataset",
    "analyze_sales_data": "Analyze sales data to extract insights",
    "generate_visualization": "Generate Python code to create data visualizations",
}


@dataclass(frozen=True)
class Settings:
    root: Path
    agent_model: str = AGENT_MODEL
    judge_model: str = JUDGE_MODEL
    table_name: str = TABLE_NAME
    system_prompt: str = SYSTEM_PROMPT
    sql_generation_prompt: str = SQL_GENERATION_PROMPT
    tool_descriptions: dict[str, str] = field(
        default_factory=lambda: dict(DEFAULT_TOOL_DESCRIPTIONS)
    )
    max_router_calls: int = MAX_ROUTER_CALLS
    code_run_timeout_seconds: float = CODE_RUN_TIMEOUT_SECONDS
    repetitions_per_version: int = REPETITIONS_PER_VERSION
    displayed_decimals: int = DISPLAYED_DECIMALS
    project_name: str = PROJECT_NAME
    phoenix_collector_endpoint: str | None = None
    phoenix_managed: bool = True
    phoenix_port: int = 6006
    openai_api_key: str | None = None
    openai_base_url: str | None = None

    @classmethod
    def from_env(cls, root: Path | None = None) -> "Settings":
        project_root = (root or Path.cwd()).resolve()
        load_dotenv(project_root / ".env", override=False)

        explicit_endpoint = os.getenv("PHOENIX_COLLECTOR_ENDPOINT", "").strip() or None
        raw_port = os.getenv("PHOENIX_PORT", "6006").strip() or "6006"
        try:
            port = int(raw_port)
        except ValueError as exc:
            raise ValueError(f"PHOENIX_PORT must be an integer, got {raw_port!r}") from exc

        return cls(
            root=project_root,
            phoenix_collector_endpoint=explicit_endpoint,
            phoenix_managed=explicit_endpoint is None,
            phoenix_port=port,
            openai_api_key=os.getenv("OPENAI_API_KEY") or None,
            openai_base_url=os.getenv("OPENAI_BASE_URL") or None,
        )

    @property
    def data_file(self) -> Path:
        return self.root / "data" / "sample_sales.parquet"

    @property
    def overall_questions_file(self) -> Path:
        return self.root / "datasets" / "overall_questions.json"

    @property
    def convergence_questions_file(self) -> Path:
        return self.root / "datasets" / "convergence_questions.json"

    @property
    def versions_dir(self) -> Path:
        return self.root / "versions"

    @property
    def results_dir(self) -> Path:
        return self.root / "results"

    @property
    def state_dir(self) -> Path:
        return self.root / ".agent_evals"

    @property
    def state_file(self) -> Path:
        return self.state_dir / "state.json"

    @property
    def phoenix_working_dir(self) -> Path:
        return self.root / ".phoenix"

    @property
    def phoenix_base_url(self) -> str:
        if self.phoenix_collector_endpoint:
            parsed = urlparse(self.phoenix_collector_endpoint)
            if parsed.scheme and parsed.netloc:
                return f"{parsed.scheme}://{parsed.netloc}{parsed.path.removesuffix('/v1/traces').rstrip('/')}"
        return f"http://127.0.0.1:{self.phoenix_port}"

    @property
    def collector_endpoint(self) -> str:
        if self.phoenix_collector_endpoint:
            endpoint = self.phoenix_collector_endpoint.rstrip("/")
            if endpoint.endswith("/v1/traces"):
                return endpoint
            return f"{endpoint}/v1/traces"
        return f"http://127.0.0.1:{self.phoenix_port}/v1/traces"

    def configure_phoenix_env(self) -> None:
        """Set process-local Phoenix paths before any Phoenix import."""
        self.phoenix_working_dir.mkdir(parents=True, exist_ok=True)
        os.environ["PHOENIX_WORKING_DIR"] = str(self.phoenix_working_dir)
        os.environ["PHOENIX_PROJECT_NAME"] = self.project_name

    def phoenix_server_env(self) -> dict[str, str]:
        env = os.environ.copy()
        env.update(
            {
                "PHOENIX_WORKING_DIR": str(self.phoenix_working_dir),
                "PHOENIX_HOST": "127.0.0.1",
                "PHOENIX_PORT": str(self.phoenix_port),
                "PHOENIX_PROJECT_NAME": self.project_name,
                "PHOENIX_TELEMETRY_ENABLED": "false",
                "PHOENIX_DISABLE_AGENT_ASSISTANT": "true",
                "PHOENIX_ENABLE_MCP_SERVER": "false",
                "PHOENIX_ENABLE_MCP_CODE_MODE": "false",
                "PHOENIX_DISABLE_MODEL_COST_AUTO_UPDATE": "true",
                "PHOENIX_ALLOW_EXTERNAL_RESOURCES": "false",
                "PHOENIX_DISABLE_RATE_LIMIT": "true",
                "PYTHONIOENCODING": "utf-8",
            }
        )
        return env


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def default_settings(root: Path | None = None, **overrides: Any) -> Settings:
    return Settings.from_env(root)

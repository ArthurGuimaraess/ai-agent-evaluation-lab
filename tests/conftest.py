from __future__ import annotations

import os
import socket
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import pytest

from agent_evals.agent.agent import SalesAgent
from agent_evals.agent.versions import load_version
from agent_evals.config import Settings
from agent_evals.domain.models import RunRecord
from agent_evals.evaluation.runner import EvaluationOutcome, evaluate_version
from agent_evals.setup import SetupSummary, run_setup
from agent_evals.tracing.backend import TracingBackend, phoenix_client
from tests.support.scripted_provider import ScriptedProvider


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@dataclass
class TestEnvironment:
    __test__ = False

    root: Path
    port: int
    settings: Settings
    backend: TracingBackend
    _client: Any | None = None
    setup_summary: SetupSummary | None = None
    providers: dict[str, ScriptedProvider] = field(default_factory=dict)
    outcomes: dict[str, EvaluationOutcome] = field(default_factory=dict)

    @property
    def client(self) -> Any:
        if self._client is None:
            raise RuntimeError("Phoenix client not initialized; call ensure_backend() first")
        return self._client

    def ensure_backend(self) -> None:
        self.backend.ensure_server()
        if self._client is None:
            self._client = phoenix_client(self.settings)

    def ensure_setup(self) -> SetupSummary:
        if self.setup_summary is None:
            self.ensure_backend()
            self.setup_summary = run_setup(
                self.settings, tracing=self.backend, client=self._client
            )
        return self.setup_summary

    def ensure_evaluated(self, version: str) -> tuple[EvaluationOutcome, ScriptedProvider]:
        self.ensure_setup()
        if version not in self.outcomes:
            provider = ScriptedProvider()
            outcome = evaluate_version(
                self.settings,
                version,
                provider_factory=lambda: provider,
                tracing=self.backend,
                client=self.client,
            )
            self.outcomes[version] = outcome
            self.providers[version] = provider
        return self.outcomes[version], self.providers[version]

    def make_agent(
        self,
        version: str = "v1",
        *,
        provider: ScriptedProvider | None = None,
        database: Any | None = None,
        tracing: Any | None = None,
    ) -> tuple[SalesAgent, ScriptedProvider]:
        resolved_provider = provider or ScriptedProvider()
        config = load_version(self.settings, version)
        agent = SalesAgent(
            settings=self.settings,
            config=config,
            provider=resolved_provider,
            database=database,
            tracing=tracing,
        )
        return agent, resolved_provider

    def run_agent(
        self,
        question: str,
        version: str = "v1",
        *,
        provider: ScriptedProvider | None = None,
        database: Any | None = None,
        tracing: Any | None = None,
    ) -> tuple[RunRecord, ScriptedProvider]:
        agent, resolved_provider = self.make_agent(
            version, provider=provider, database=database, tracing=tracing
        )
        return agent.run(question), resolved_provider


@pytest.fixture(scope="session")
def env(tmp_path_factory: pytest.TempPathFactory) -> Any:
    root = tmp_path_factory.mktemp("agent-evals-workspace")
    port = _free_port()
    protected = [
        "PHOENIX_COLLECTOR_ENDPOINT",
        "PHOENIX_PORT",
        "PHOENIX_WORKING_DIR",
        "PHOENIX_PROJECT_NAME",
        "PHOENIX_HOST",
        "PHOENIX_TELEMETRY_ENABLED",
        "PHOENIX_DISABLE_AGENT_ASSISTANT",
        "PHOENIX_ENABLE_MCP_SERVER",
        "PHOENIX_ENABLE_MCP_CODE_MODE",
        "PHOENIX_DISABLE_MODEL_COST_AUTO_UPDATE",
        "PHOENIX_ALLOW_EXTERNAL_RESOURCES",
        "PHOENIX_DISABLE_RATE_LIMIT",
        "PYTHONIOENCODING",
    ]
    saved_env = {key: os.environ.get(key) for key in protected}
    os.environ.pop("PHOENIX_COLLECTOR_ENDPOINT", None)
    os.environ["PHOENIX_PORT"] = str(port)

    settings = Settings(root=root, phoenix_port=port)
    backend = TracingBackend(settings)
    environment = TestEnvironment(root=root, port=port, settings=settings, backend=backend)
    try:
        yield environment
    finally:
        backend.shutdown()
        backend.stop_managed_server()
        for key, value in saved_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def wait_for_spans(
    env: TestEnvironment,
    predicate: Callable[[Any], bool] | None = None,
    *,
    timeout: float = 20.0,
) -> Any:
    deadline = time.monotonic() + timeout
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        try:
            frame = env.client.spans.get_spans_dataframe(
                project_name=env.settings.project_name
            )
            if frame is not None and (predicate is None or predicate(frame)):
                return frame
        except Exception as exc:  # Phoenix may still be ingesting spans
            last_error = exc
        time.sleep(0.25)
    if last_error is not None:
        raise AssertionError(f"spans did not become available: {last_error}") from last_error
    raise AssertionError("spans did not satisfy the expected condition before timeout")

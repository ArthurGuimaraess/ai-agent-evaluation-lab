from __future__ import annotations

import contextlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Iterator, Sequence

from agent_evals.config import Settings
from agent_evals.errors import PhoenixBackendError


def _health_url(base_url: str) -> str:
    return f"{base_url.rstrip('/')}/v1/projects"


def is_server_healthy(base_url: str, timeout: float = 2.0) -> bool:
    request = urllib.request.Request(_health_url(base_url), method="GET")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status == 200
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        return False


def _find_phoenix_executable() -> str:
    alongside_python = Path(sys.executable).with_name("phoenix.exe" if os.name == "nt" else "phoenix")
    if alongside_python.exists():
        return str(alongside_python)
    found = shutil.which("phoenix")
    if found:
        return found
    raise PhoenixBackendError(
        "phoenix executable not found. Install the project with `pip install -e \".[dev]\"`."
    )


class TracingBackend:
    """Owns the Phoenix server lifecycle and creates OpenTelemetry spans."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._tracer: Any | None = None
        self._provider: Any | None = None
        self._server_process: subprocess.Popen[bytes] | None = None
        self._ensured = False

    @property
    def base_url(self) -> str:
        return self.settings.phoenix_base_url

    @property
    def pid_file(self) -> Path:
        return self.settings.phoenix_working_dir / "server.pid"

    @property
    def log_file(self) -> Path:
        return self.settings.phoenix_working_dir / "server.log"

    def _spawn_server(self) -> subprocess.Popen[bytes]:
        executable = _find_phoenix_executable()
        self.settings.phoenix_working_dir.mkdir(parents=True, exist_ok=True)
        log_handle = open(self.log_file, "ab")
        popen_kwargs: dict[str, Any] = {
            "env": self.settings.phoenix_server_env(),
            "stdin": subprocess.DEVNULL,
            "stdout": log_handle,
            "stderr": subprocess.STDOUT,
            "cwd": str(self.settings.root),
        }
        if os.name == "nt":
            popen_kwargs["creationflags"] = (
                getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
                | getattr(subprocess, "DETACHED_PROCESS", 0)
            )
        else:
            popen_kwargs["start_new_session"] = True
        try:
            process = subprocess.Popen(
                [
                    executable,
                    "serve",
                    "--no-internet",
                    "--port",
                    str(self.settings.phoenix_port),
                ],
                **popen_kwargs,
            )
        except OSError as exc:
            raise PhoenixBackendError(f"could not launch Phoenix server: {exc}") from exc
        finally:
            log_handle.close()
        self.pid_file.write_text(str(process.pid), encoding="utf-8")
        return process

    def _log_tail(self, max_chars: int = 2000) -> str:
        if not self.log_file.exists():
            return ""
        try:
            text = self.log_file.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""
        return text[-max_chars:].strip()

    def ensure_server(self, timeout: float = 60.0) -> None:
        if self._ensured:
            return
        self.settings.configure_phoenix_env()
        if is_server_healthy(self.base_url):
            self._ensured = True
            return
        if not self.settings.phoenix_managed:
            raise PhoenixBackendError(
                f"PHOENIX_COLLECTOR_ENDPOINT is set to {self.settings.phoenix_collector_endpoint!r}, "
                f"but Phoenix is not reachable at {self.base_url}. "
                "Start that server yourself or unset the variable to use the managed local server."
            )
        process = self._spawn_server()
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if is_server_healthy(self.base_url):
                self._server_process = process
                self._ensured = True
                return
            exit_code = process.poll()
            if exit_code is not None:
                tail = self._log_tail()
                raise PhoenixBackendError(
                    f"Phoenix server exited with code {exit_code} before becoming ready. "
                    f"Log tail:\n{tail}"
                )
            time.sleep(0.5)
        tail = self._log_tail()
        raise PhoenixBackendError(
            f"Phoenix did not become ready at {self.base_url} within {timeout:.0f}s. "
            f"Log tail:\n{tail}"
        )

    def _ensure_tracer(self) -> Any:
        if self._tracer is not None:
            return self._tracer
        self.ensure_server()
        try:
            from opentelemetry import trace
            from opentelemetry.sdk.trace import TracerProvider
            from phoenix.otel import register
        except ImportError as exc:
            raise PhoenixBackendError(f"Phoenix tracing dependencies are unavailable: {exc}") from exc

        provider = register(
            endpoint=self.settings.collector_endpoint,
            project_name=self.settings.project_name,
            batch=False,
            set_global_tracer_provider=False,
            auto_instrument=False,
            verbose=False,
        )
        if provider is None:
            provider = trace.get_tracer_provider()
        if not isinstance(provider, TracerProvider):
            raise PhoenixBackendError("Phoenix register() did not return a TracerProvider")
        self._provider = provider
        self._tracer = provider.get_tracer("agent_evals")
        return self._tracer

    @contextlib.contextmanager
    def span(
        self,
        name: str,
        kind: str,
        attributes: dict[str, Any] | None = None,
    ) -> Iterator[Any]:
        tracer = self._ensure_tracer()
        attrs: dict[str, Any] = {"openinference.span.kind": kind}
        if attributes:
            for key, value in attributes.items():
                if value is None:
                    continue
                if isinstance(value, (dict, list, tuple)):
                    try:
                        attrs[key] = json.dumps(value, default=str)
                    except TypeError:
                        attrs[key] = str(value)
                else:
                    attrs[key] = value
        with tracer.start_as_current_span(name) as span:
            for key, value in attrs.items():
                span.set_attribute(key, value)
            yield span

    def record_llm_span(
        self,
        purpose: str,
        *,
        model: str,
        input_text: str,
        output_text: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> contextlib.AbstractContextManager[Any]:
        attrs: dict[str, Any] = {
            "llm.model_name": model,
            "llm.provider": "openai",
            "llm.system": "openai",
            "input.value": input_text,
            "input.mime_type": "text/plain",
        }
        if output_text:
            attrs["output.value"] = output_text
            attrs["output.mime_type"] = "text/plain"
        if metadata:
            attrs.update(metadata)
        return self.span(f"model_call.{purpose}", "LLM", attrs)

    def flush(self) -> None:
        if self._provider is not None:
            self._provider.force_flush()

    def shutdown(self) -> None:
        self.flush()
        if self._provider is not None:
            self._provider.shutdown()
            self._provider = None
            self._tracer = None

    def stop_managed_server(self) -> None:
        """Stop a server started by this process, if it is still tracked."""
        process = self._server_process
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
        self._server_process = None
        self._ensured = False


def phoenix_client(settings: Settings) -> Any:
    """Create a Phoenix Client without importing Phoenix at package import time."""
    settings.configure_phoenix_env()
    from phoenix.client import Client

    return Client(base_url=settings.phoenix_base_url)


def join_attributes(values: Sequence[str]) -> str:
    return "\n".join(values)

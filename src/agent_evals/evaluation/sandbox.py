from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from agent_evals.data.sales import strip_markdown_fences


@dataclass(frozen=True)
class CodeRunResult:
    ok: bool
    returncode: int | None
    timed_out: bool
    stdout: str
    stderr: str


def _minimal_env(config_dir: str) -> dict[str, str]:
    env: dict[str, str] = {
        "MPLBACKEND": "Agg",
        "MPLCONFIGDIR": config_dir,
        "PYTHONIOENCODING": "utf-8",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    for key in ("PATH", "SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "COMSPEC", "TEMP", "TMP", "HOME"):
        value = os.environ.get(key)
        if value:
            env[key] = value
    return env


def run_chart_code(code: str, *, timeout_seconds: float) -> CodeRunResult:
    """Run generated chart code in a separate process and a temporary directory."""
    cleaned = strip_markdown_fences(code, "python")
    with tempfile.TemporaryDirectory(prefix="agent-evals-chart-") as tmp:
        tmp_path = Path(tmp)
        script = tmp_path / "generated_chart.py"
        script.write_text(cleaned + "\n", encoding="utf-8")
        config_dir = tmp_path / ".mplconfig"
        config_dir.mkdir()
        env = _minimal_env(str(config_dir))
        creationflags = 0
        if os.name == "nt":
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            completed = subprocess.run(
                [sys.executable, "-I", str(script)],
                cwd=str(tmp_path),
                env=env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_seconds,
                creationflags=creationflags,
                check=False,
            )
            return CodeRunResult(
                ok=completed.returncode == 0,
                returncode=completed.returncode,
                timed_out=False,
                stdout=completed.stdout or "",
                stderr=completed.stderr or "",
            )
        except subprocess.TimeoutExpired as exc:
            stdout = exc.stdout.decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            stderr = exc.stderr.decode("utf-8", "replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            return CodeRunResult(
                ok=False,
                returncode=None,
                timed_out=True,
                stdout=stdout,
                stderr=stderr,
            )
        except OSError as exc:
            return CodeRunResult(
                ok=False,
                returncode=None,
                timed_out=False,
                stdout="",
                stderr=str(exc),
            )

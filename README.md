# AI Agent Evaluation Lab

An educational Python lab for tracing, evaluating, and comparing versions of a tool-using sales-data agent with [Arize Phoenix](https://arize.com/docs/phoenix), OpenTelemetry/OpenInference, deterministic checks, and LLM-as-a-judge evaluators.

The project is built around two versions of the same agent (`v1` and `v2`), two fixed test sets, six evaluators, and one side-by-side comparison table. It is intended for learning how agent evaluation works in practice, not as a production evaluation platform.

## At a glance

| Scope | Documented baseline |
| --- | --- |
| Agent workflow | SQL lookup, analysis, and chart-code generation |
| Evaluation | 6 evaluators, 2 agent versions, 2 fixed test sets |
| Verification | 21 offline tests passed; 2 live tests excluded from that run |
| Observability | Local Arize Phoenix, OpenTelemetry, and OpenInference |
| Live model validation | Not performed; no real-model quality claim |

**Start here:** [Installation](#installation) · [Run offline tests](#offline-tests-simulated-no-api-key) · [Architecture](#architecture) · [Results](#results) · [Limitations](#test-and-quality-notes)

### Portfolio focus

The lab demonstrates an evaluation-first workflow: instrument an agent, collect traces and structured run records, evaluate tool selection and outputs, then compare versions against the same questions. The local deterministic baseline makes regressions reproducible without an external model API.

> **Educational project and AI disclosure:** This repository is an educational project developed with AI coding assistance for implementation, tests, documentation, and review. The project owner is responsible for reviewing and maintaining the code and for deciding whether it is suitable for publication. Use it as a learning artifact and inspect the results critically.

## Attribution and educational use

This project is an educational implementation inspired by the DeepLearning.AI short course **Evaluating AI Agents**, built in partnership with **Arize AI** and taught by **John Gilhuly** and **Aman Khan**.

- Course page: <https://www.deeplearning.ai/courses/evaluating-ai-agents>
- Arize Phoenix documentation: <https://arize.com/docs/phoenix>

This project is **not affiliated with, endorsed by, or sponsored by DeepLearning.AI or Arize AI**. DeepLearning.AI, Arize AI, Arize Phoenix, and their respective logos are trademarks of their owners.

No course videos, slides, quizzes, notebooks, or original course datasets are redistributed in this repository. The sample data, questions, implementation, tests, and documentation here were created for this project. The local course specification and internal planning notes used during development are intentionally kept out of the publication candidate set; see [License and publication status](#license-and-publication-status).

## What it demonstrates

- A small router-and-skills agent with three tools: SQL lookup, analysis, and chart-code generation.
- Nested OpenTelemetry spans for every router step, tool call, SQL execution, model call, and chart step.
- Six evaluators: five overall evaluators plus a path/convergence evaluator.
- A deterministic offline test suite that uses a test-only scripted provider and makes no external model API calls (Phoenix uses local loopback networking).
- Optional live evaluation through an OpenAI-compatible provider; real-model validation is deliberately not enabled by default.
- Phoenix experiments and a compact comparison table for `v1` and `v2`.

## Architecture

```mermaid
flowchart TD
    CLI["CLI: python -m agent_evals<br/>setup | ask | evaluate | compare"] --> CFG["config.py / Settings"]
    CLI --> SETUP["setup.py"]
    CLI --> ASK["evaluation/runner.py: ask"]
    CLI --> EVAL["evaluation/runner.py: evaluate_version"]
    CLI --> CMP["presentation/comparison.py"]

    SETUP --> FILES["Generated locally:<br/>data/, datasets/, versions/, results/"]
    SETUP --> PHX[("Phoenix local server")]

    ASK --> AGENT["agent/agent.py: SalesAgent"]
    EVAL --> AGENT
    EVAL --> EVALUATORS["evaluation/evaluators.py<br/>5 overall evaluators + Convergence Eval"]
    EVAL --> PHX

    AGENT --> PROVIDER["providers/base.py<br/>ModelProvider"]
    PROVIDER --> SCRIPTED["tests/support/scripted_provider.py<br/>test-only deterministic provider"]
    PROVIDER --> OPENAI["providers/openai_provider.py<br/>optional live provider"]
    AGENT --> DB["DuckDB over sales table"]
    AGENT --> SPANS["tracing/backend.py<br/>OpenTelemetry / OpenInference spans"]

    SPANS --> PHX
    EVALUATORS --> JUDGES["evaluation/judges.py<br/>tool-call, clarity, entity judges"]
    EVALUATORS --> SANDBOX["evaluation/sandbox.py<br/>subprocess code check"]
    JUDGES --> PROVIDER

    PHX --> TRACES["Projects: traces<br/>AgentRun, router_call, tools, model calls"]
    PHX --> EXPERIMENTS["Datasets and experiments<br/>Overall Experiment v1/v2<br/>Convergence Eval v1/v2"]
    EVAL --> RESULTS["results/&lt;version&gt;.json<br/>.agent_evals/state.json"]
    RESULTS --> CMP
```

### Main components

| Area | Files | Responsibility |
|---|---|---|
| CLI and settings | `cli.py`, `config.py`, `setup.py` | Commands, environment/configuration, sample data and dataset initialization |
| Agent | `agent/agent.py`, `agent/prompts.py`, `agent/versions.py` | Router loop, three tools, run records, version prompt overrides |
| Providers | `providers/base.py`, `providers/openai_provider.py` | Provider interface and optional OpenAI-compatible API adapter |
| Evaluation | `evaluation/evaluators.py`, `judges.py`, `sandbox.py`, `runner.py` | Deterministic checks, LLM judges, code execution, experiments |
| Tracing | `tracing/backend.py` | Local Phoenix lifecycle, span export, project/dataset integration |
| Persistence | `evaluation/state.py`, `evaluation/results.py`, `presentation/comparison.py` | Evaluation order, version results, comparison table |
| Tests | `tests/spec/test_spec.py`, `tests/live/test_live.py`, `tests/support/scripted_provider.py` | Offline specification tests, optional live tests, deterministic test provider |

### Evaluators

| Evaluator | Kind | What it checks |
|---|---|---|
| `function_calling_eval` | LLM judge | Whether each tool call is appropriate for the question; run score is the mean over calls, and no calls score `0` |
| `evaluate_sql_result` | Deterministic | Whether digits in the lookup result match the expected reference digits; no lookup response scores `1` |
| `evaluate_clarity` | LLM judge | Whether the final answer is `clear` or `unclear` |
| `evaluate_entity_correctness` | LLM judge | Whether entities in the final answer are `correct` or `incorrect` |
| `code_is_runnable` | Deterministic sandbox | Whether generated visualization code runs without error in a subprocess with a timeout |
| `Convergence Eval` | Deterministic path metric | For completed runs, `optimal_path_length / actual_path_length`; failed runs score `0` and are excluded from the optimal path length |

The test set contains 7 overall questions and 6 paraphrased convergence questions. The optimal path length is determined from completed convergence runs.

### Trace shape

A typical successful lookup-and-analysis question produces one `AgentRun` chain containing nested `router_call` chains, `model_call.router` LLM spans, `handle_tool_calls`, tool spans, `model_call.sql_generation`, `execute_sql_query`, and `model_call.analysis`. Judge calls are not recorded as agent trace spans, and judge prompts are not stored in run records.

## Project layout

```text
.
├── pyproject.toml
├── requirements.lock
├── .gitignore
├── README.md
├── src/agent_evals/
│   ├── agent/
│   ├── data/
│   ├── domain/
│   ├── evaluation/
│   ├── presentation/
│   ├── providers/
│   ├── tracing/
│   ├── cli.py
│   ├── config.py
│   └── setup.py
└── tests/
    ├── conftest.py
    ├── live/test_live.py
    ├── spec/test_spec.py
    └── support/scripted_provider.py
```

Generated and local-only paths such as `.venv/`, `.env*`, `.tmp/`, `.phoenix/`, `.agent_evals/`, `data/`, `datasets/`, `versions/`, `results/`, local databases, caches, and internal planning documents are ignored by Git.

## Requirements

- Python 3.12
- Windows PowerShell is the tested shell in this repo; the Python code and tests are otherwise standard Python tooling.
- No external model API key or paid API is required for the offline test suite. Dependencies must be installed first, and Phoenix uses local networking.

## Installation

Run these commands from the repository root in PowerShell:

```powershell
# Run from the repository root.
$env:PYTHONIOENCODING = "utf-8"

py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

For a reproducible Windows environment using the pinned lock file:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.lock
.\.venv\Scripts\python.exe -m pip install -e . --no-deps
```

`requirements.lock` was generated from a Windows environment and includes Windows-specific packages; regenerate it on another platform if needed.

## Configuration

Configuration is read from environment variables or a local `.env` file in the project root. `.env` and `.env.*` files are ignored by Git; never commit credentials.

| Variable | Required | Purpose |
|---|---:|---|
| `OPENAI_API_KEY` | For live calls only | API key for `ask`, `evaluate`, and live tests |
| `OPENAI_BASE_URL` | No | Optional OpenAI-compatible API base URL |
| `PHOENIX_COLLECTOR_ENDPOINT` | No | Existing Phoenix collector endpoint; when set, a local managed Phoenix server is not started |
| `PHOENIX_PORT` | No | Local Phoenix port when using the managed server (default `6006`) |

When `PHOENIX_COLLECTOR_ENDPOINT` is unset, the program starts a local Phoenix server bound to `127.0.0.1` and stores its state under the ignored `.phoenix/` directory. The server runs with telemetry, assistant, MCP, cost auto-update, external resources, and rate limiting disabled.

Do not use the `ScriptedProvider` in production. It lives under `tests/support/` and is injected only by tests and explicit offline demonstrations; production code has no path that selects it.

## Offline tests (simulated, no API key)

```powershell
# Run from the repository root.
$env:PYTHONIOENCODING = "utf-8"
.\.venv\Scripts\python.exe -m pytest -m "not live" -v
```

Stop any other local Phoenix instance before running the suite. Phoenix binds the shared OTLP gRPC port `4317`; a concurrently running local Phoenix server can prevent the isolated test fixture servers from starting.

The offline suite verifies setup, dataset upload, agent loop behavior, tool-style JSON handling, clean SQL execution, error recovery, analysis fallback, chart generation, step limits, trace structure, judge-prompt isolation, all six evaluators, sandbox timeout/escape behavior, convergence scoring, version prompt changes, and the comparison table.

Expected offline result:

```text
21 passed, 2 deselected
```

The two `live` tests are selected with `-m live` and are skipped automatically when `OPENAI_API_KEY` is not set.

## Demo (live mode, requires authorization)

The commands below call the configured OpenAI-compatible provider and may incur API costs. Run them only with explicit authorization and your own key. This repository's verification baseline is offline; the live adapter has not been validated against a real API in this preparation pass.

```powershell
$env:OPENAI_API_KEY = "your-key-here"
$env:PYTHONIOENCODING = "utf-8"

.\.venv\Scripts\python.exe -m agent_evals setup
.\.venv\Scripts\python.exe -m agent_evals ask "Which product SKU sold the most units?"
.\.venv\Scripts\python.exe -m agent_evals evaluate --version v1
.\.venv\Scripts\python.exe -m agent_evals evaluate --version v2
.\.venv\Scripts\python.exe -m agent_evals compare
```

Then open the local Phoenix UI:

```powershell
Start-Process "http://127.0.0.1:6006"
```

Useful Phoenix locations:

- **Projects → `evaluating-agent`** for traces and nested spans.
- **Datasets** for `overall_experiment_inputs-*` and `convergence_questions-*`.
- **Experiments** `Overall Experiment v1`, `Overall Experiment v2`, `Convergence Eval v1`, and `Convergence Eval v2` for per-example outputs and evaluator annotations.

`setup` creates the generated workspace files locally and can run without an API key. `ask` and `evaluate` need a configured provider and API key. If the CLI is run from a different directory, pass a workspace root through the Python API or use the project root as the working directory.

## Results

### Simulated results (deterministic test provider)

The table below is the expected result of the offline deterministic tests. It is produced with `ScriptedProvider`, not by a real language model, and must not be interpreted as model quality.

| version | function_calling_eval | evaluate_sql_result | evaluate_clarity | evaluate_entity_correctness | code_is_runnable | convergence | optimal_path_length | failed_runs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| v1 | 0.93 | 0.86 | 0.86 | 0.86 | 0.86 | 0.79 | 5 | 1 |
| v2 | 0.93 | 0.71 | 0.86 | 0.86 | 0.86 | 0.79 | 5 | 1 |

**Interpretation:** In this scripted comparison, the SQL-result score decreases from 0.86 in v1 to 0.71 in v2 because of an intentionally introduced SQL-output formatting failure. The other reported metrics remain unchanged. This illustrates regression detection in the evaluation pipeline, not a conclusion about real-model performance.

The deterministic fixtures intentionally plant specific failures: an inaccurate store aggregation, a chart-code variable error, unclear phrasing, a wrong entity, a failed convergence run, and a `v2` SQL response prefixed with reasoning text. These examples test the evaluator pipeline; they are not claims about a real model.

### Real-model results

No paid API calls were used during preparation. Real-model results are therefore **not available** in this repository, and no real-model comparison table is claimed. Live runs may produce different scores because real models and LLM judges are nondeterministic. Run the live commands only after authorization and record the resulting provider, model names, date, and scores explicitly.

Although the default live models are `gpt-4o-mini` for the agent and `gpt-4o` for judges, those defaults are configuration, not evidence of live behavior. The live tests (`L1`, `L2`) are skipped without `OPENAI_API_KEY`.

## Test and quality notes

- The offline tests use `tests/conftest.py` to create isolated Phoenix workspaces on dynamic ports and restore environment variables afterward.
- The generated chart-code check runs in a subprocess with a timeout and minimal environment. It is a controlled safety measure, **not a hardened security sandbox**; never execute untrusted generated code with it.
- The convergence score measures path efficiency relative to the best completed run in the sample; it does not prove the path is semantically optimal.
- LLM judges return one of two labels and are not perfectly accurate.
- Some evaluator rules intentionally mirror the course exercise, including scoring `1` for `evaluate_sql_result` when no lookup response exists and for `code_is_runnable` when no visualization response exists.

## Legal, attribution, and publication notes

The following is a practical compliance summary, not legal advice:

- DeepLearning.AI's Terms of Use grant a limited, personal, non-commercial right to use the platform and prohibit selling, licensing, distributing, copying, modifying, publishing, or creating derivative works from its content without authorization. Its help center says short-course GitHub repositories are not publicly shared.
- DeepLearning.AI community guidance allows sharing project code inspired by its courses when DeepLearning.AI is cited, but prohibits sharing complete course materials or complete solutions to programming assignments.
- Arize Phoenix is licensed under the Elastic License 2.0 (ELv2), which permits broad use but restricts offering Phoenix as a hosted/managed service and requires preserving notices. Phoenix client, OpenTelemetry, and OpenInference packages use Apache 2.0. This repository depends on those packages; it does not vendor or redistribute Phoenix source code.
- This repository does not include original course videos, slides, notebooks, quizzes, or datasets. The course-derived local specification (`evaluating-ai-agents-spec-*.md`) and internal planning notes (`resolved-decisions.md`) are intentionally excluded from publication candidates.
- The project owner authorized public educational/portfolio publication based on the course's sharing guidance. The local course-derived specification and planning notes remain excluded from the repository; this project does not include original course videos, slides, notebooks, quizzes, or datasets.

## License and publication status

No open-source license has been selected yet. No license is granted for third-party course materials, and nothing in this repository should be read as granting rights to them. The repository is published as an educational portfolio project; all third-party names, trademarks, and materials remain the property of their respective owners.

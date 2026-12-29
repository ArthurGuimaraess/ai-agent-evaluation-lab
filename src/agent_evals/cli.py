from __future__ import annotations

import argparse
import sys
from typing import Any, Sequence

from agent_evals.config import Settings
from agent_evals.errors import AgentEvalsError
from agent_evals.evaluation.runner import ProviderFactory, ask, evaluate_version
from agent_evals.presentation.comparison import render_comparison
from agent_evals.setup import run_setup
from agent_evals.tracing.backend import TracingBackend


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m agent_evals",
        description="Run, trace, evaluate and compare versions of the sales-data assistant.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser(
        "setup",
        help="Create sample data, test sets and versions, then upload the test sets to Phoenix.",
    )

    ask_parser = subparsers.add_parser("ask", help="Run the agent once and print its final answer.")
    ask_parser.add_argument("question", help="Question for the agent")
    ask_parser.add_argument(
        "--version",
        default="v1",
        help="Agent version file under versions/ (default: v1)",
    )

    evaluate_parser = subparsers.add_parser(
        "evaluate",
        help="Run the overall and path experiments for one version and write results/<version>.json.",
    )
    evaluate_parser.add_argument(
        "--version", required=True, help="Agent version file under versions/"
    )

    subparsers.add_parser(
        "compare", help="Print scores for every evaluated version in evaluation order."
    )
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    settings: Settings | None = None,
    provider_factory: ProviderFactory | None = None,
    tracing: TracingBackend | None = None,
    client: Any | None = None,
) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    resolved_settings = settings or Settings.from_env()
    try:
        if args.command == "setup":
            summary = run_setup(resolved_settings, tracing=tracing, client=client)
            print(f"Overall dataset: {summary.overall_dataset_name}")
            print(f"Convergence dataset: {summary.convergence_dataset_name}")
            print(f"State: {summary.state_file}")
            print(f"Results directory: {summary.results_dir}")
            return 0
        if args.command == "ask":
            result = ask(
                resolved_settings,
                args.question,
                version=args.version,
                provider_factory=provider_factory,
                tracing=tracing,
            )
            print(result.text)
            return 0
        if args.command == "evaluate":
            outcome = evaluate_version(
                resolved_settings,
                args.version,
                provider_factory=provider_factory,
                tracing=tracing,
                client=client,
            )
            print(f"Evaluated {args.version}: {outcome.results_file}")
            return 0
        if args.command == "compare":
            print(render_comparison(resolved_settings))
            return 0
        parser.error(f"unknown command: {args.command}")
        return 2
    except (AgentEvalsError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

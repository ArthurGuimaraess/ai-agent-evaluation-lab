from __future__ import annotations

import dataclasses
import os
from pathlib import Path

import pytest

from agent_evals.agent.prompts import tool_definitions
from agent_evals.agent.versions import load_version
from agent_evals.data.datasets import OVERALL_QUESTIONS
from agent_evals.evaluation.evaluators import (
    judge_clarity,
    judge_entity,
    judge_tool_calls,
)
from agent_evals.evaluation.judges import (
    CLARITY_JUDGE,
    ENTITY_JUDGE,
    JUDGE_LABELS,
    TOOL_CALL_JUDGE,
)
from agent_evals.evaluation.runner import ask
from agent_evals.providers.openai_provider import OpenAIProvider
from tests.conftest import TestEnvironment

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(
        not os.getenv("OPENAI_API_KEY"),
        reason="OPENAI_API_KEY is not set; live tests are skipped without authorization",
    ),
]

O1 = OVERALL_QUESTIONS[0][1]
O3 = OVERALL_QUESTIONS[2][1]


def _live_settings(env: TestEnvironment):
    return dataclasses.replace(
        env.settings,
        openai_api_key=os.getenv("OPENAI_API_KEY"),
        openai_base_url=os.getenv("OPENAI_BASE_URL") or None,
    )


def test_l1_live_agent_answers_store_question(env: TestEnvironment) -> None:
    env.ensure_setup()
    settings = _live_settings(env)
    result = ask(settings, O3, version="v1", tracing=env.backend)
    assert any(
        call.name == "lookup_sales_data" for call in result.record.tool_calls
    )
    assert "2970" in result.record.final_output


def test_l2_live_judges_return_labels_and_explanations(env: TestEnvironment) -> None:
    env.ensure_setup()
    settings = _live_settings(env)
    result = ask(settings, O1, version="v1", tracing=env.backend)
    record = result.record
    config = load_version(settings, "v1")
    provider = OpenAIProvider(settings)
    definitions = tool_definitions(config.tool_descriptions)

    tool_verdicts = judge_tool_calls(
        provider,
        model=settings.judge_model,
        question=record.question,
        record=record,
        tool_definitions=definitions,
    )
    assert tool_verdicts
    for _call, verdict in tool_verdicts:
        assert verdict.label in JUDGE_LABELS[TOOL_CALL_JUDGE.kind]
        assert verdict.explanation.strip()

    clarity = judge_clarity(
        provider,
        model=settings.judge_model,
        question=record.question,
        record=record,
    )
    assert clarity.label in JUDGE_LABELS[CLARITY_JUDGE.kind]
    assert clarity.explanation.strip()

    entity = judge_entity(
        provider,
        model=settings.judge_model,
        question=record.question,
        record=record,
    )
    assert entity.label in JUDGE_LABELS[ENTITY_JUDGE.kind]
    assert entity.explanation.strip()

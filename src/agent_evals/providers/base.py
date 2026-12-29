from __future__ import annotations

from typing import Any, Protocol, TypeVar

from pydantic import BaseModel

from agent_evals.domain.models import ChatMessage, JudgeRequest, ToolDefinition

StructuredT = TypeVar("StructuredT", bound=BaseModel)


class ModelProvider(Protocol):
    def chat(
        self,
        messages: list[ChatMessage],
        *,
        tools: list[ToolDefinition],
        purpose: str,
        model: str,
    ) -> ChatMessage: ...

    def structured(
        self,
        *,
        prompt: str,
        response_model: type[StructuredT],
        purpose: str,
        context: dict[str, Any],
        model: str,
    ) -> StructuredT: ...

    def judge(self, request: JudgeRequest, *, model: str) -> str: ...

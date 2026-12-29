from __future__ import annotations

import json
from typing import Any, TypeVar

from pydantic import BaseModel

from agent_evals.config import Settings
from agent_evals.domain.models import ChatMessage, JudgeRequest, ToolCall, ToolDefinition
from agent_evals.errors import ConfigurationError, ProviderError, StructuredOutputError

StructuredT = TypeVar("StructuredT", bound=BaseModel)


def _chat_messages(messages: list[ChatMessage]) -> list[dict[str, Any]]:
    converted: list[dict[str, Any]] = []
    for message in messages:
        entry: dict[str, Any] = {"role": message.role, "content": message.content}
        if message.role == "assistant" and message.tool_calls:
            entry["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": json.dumps(call.arguments),
                    },
                }
                for call in message.tool_calls
            ]
            if not message.content:
                entry["content"] = None
        if message.role == "tool":
            if message.tool_call_id is None:
                raise ProviderError("tool messages must include tool_call_id")
            entry["tool_call_id"] = message.tool_call_id
        converted.append(entry)
    return converted


class OpenAIProvider:
    """OpenAI-compatible chat completions provider.

    The OpenAI SDK client is created lazily so importing or testing the package
    never requires credentials or network access.
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._client: Any | None = None

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not self.settings.openai_api_key:
            raise ConfigurationError(
                "OPENAI_API_KEY is not set. Live model calls need an authorized OpenAI-compatible provider."
            )
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ConfigurationError("the openai package is not installed") from exc
        kwargs: dict[str, Any] = {
            "api_key": self.settings.openai_api_key,
            "max_retries": 1,
            "timeout": 60.0,
        }
        if self.settings.openai_base_url:
            kwargs["base_url"] = self.settings.openai_base_url
        self._client = OpenAI(**kwargs)
        return self._client

    def chat(
        self,
        messages: list[ChatMessage],
        *,
        tools: list[ToolDefinition],
        purpose: str,
        model: str,
    ) -> ChatMessage:
        client = self._get_client()
        request: dict[str, Any] = {
            "model": model,
            "messages": _chat_messages(messages),
        }
        if tools:
            request["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.parameters,
                    },
                }
                for tool in tools
            ]
        try:
            response = client.chat.completions.create(**request)
        except Exception as exc:
            raise ProviderError(f"model request failed during {purpose}: {exc}") from exc

        if not response.choices:
            raise ProviderError(f"model returned no choices during {purpose}")
        message = response.choices[0].message
        raw_calls = message.tool_calls or []
        tool_calls: list[ToolCall] = []
        valid_names = {tool.name for tool in tools}
        for raw in raw_calls:
            if raw.type != "function":
                raise ProviderError(f"unsupported tool call type {raw.type!r} during {purpose}")
            try:
                arguments = json.loads(raw.function.arguments or "{}")
            except json.JSONDecodeError as exc:
                raise ProviderError(
                    f"model produced invalid JSON arguments during {purpose}: {exc}"
                ) from exc
            if not isinstance(arguments, dict):
                raise ProviderError(f"tool arguments must be a JSON object during {purpose}")
            if raw.function.name not in valid_names:
                raise ProviderError(
                    f"model requested unknown tool {raw.function.name!r} during {purpose}"
                )
            tool_calls.append(
                ToolCall(id=raw.id, name=raw.function.name, arguments=arguments)
            )
        return ChatMessage(
            role="assistant",
            content=message.content or "",
            tool_calls=tool_calls,
        )

    def structured(
        self,
        *,
        prompt: str,
        response_model: type[StructuredT],
        purpose: str,
        context: dict[str, Any],
        model: str,
    ) -> StructuredT:
        client = self._get_client()
        schema = response_model.model_json_schema()
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": response_model.__name__,
                        "schema": schema,
                        "strict": True,
                    },
                },
            )
            content = response.choices[0].message.content or ""
            return response_model.model_validate_json(content)
        except Exception as exc:
            raise StructuredOutputError(
                f"structured output failed during {purpose}: {exc}"
            ) from exc

    def judge(self, request: JudgeRequest, *, model: str) -> str:
        client = self._get_client()
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": request.prompt}],
                temperature=0,
            )
            return response.choices[0].message.content or ""
        except Exception as exc:
            raise ProviderError(f"judge call failed during {request.kind}: {exc}") from exc

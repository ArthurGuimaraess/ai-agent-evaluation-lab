from __future__ import annotations

import contextlib
import json
from typing import Any, Iterator

from agent_evals.agent.prompts import (
    analysis_prompt,
    sql_prompt,
    tool_definitions,
    visualization_code_prompt,
    visualization_config_prompt,
)
from agent_evals.config import Settings
from agent_evals.data.sales import SalesDatabase, clean_sql, strip_markdown_fences
from agent_evals.domain.models import (
    AgentConfig,
    ChartConfig,
    ChatMessage,
    MessageToolCall,
    RunRecord,
    StoredMessage,
    ToolCallRecord,
    ToolDefinition,
    ToolResponseRecord,
)
from agent_evals.errors import AgentRunError, ProviderError, StructuredOutputError
from agent_evals.providers.base import ModelProvider
from agent_evals.tracing.backend import TracingBackend

NO_ANALYSIS = "No analysis could be generated"
NO_DATA_ANALYSIS = "No data was provided to analyze."
FALLBACK_CHART_TYPE = "line"
FALLBACK_X_AXIS = "date"
FALLBACK_Y_AXIS = "value"


class SalesAgent:
    def __init__(
        self,
        *,
        settings: Settings,
        config: AgentConfig,
        provider: ModelProvider,
        database: SalesDatabase | None = None,
        tracing: TracingBackend | None = None,
    ) -> None:
        self.settings = settings
        self.config = config
        self.provider = provider
        self.database = database or SalesDatabase(settings)
        self.tracing = tracing
        self.tools: list[ToolDefinition] = tool_definitions(config.tool_descriptions)
        self.last_visualization_config: ChartConfig | None = None

    @contextlib.contextmanager
    def _span(
        self, name: str, kind: str, attributes: dict[str, Any] | None = None
    ) -> Iterator[Any]:
        if self.tracing is None:
            yield None
            return
        with self.tracing.span(name, kind, attributes) as span:
            yield span

    @contextlib.contextmanager
    def _llm_call(
        self, purpose: str, messages: list[ChatMessage], input_text: str
    ) -> Iterator[Any]:
        attrs: dict[str, Any] = {}
        if self.tracing is None:
            yield None
            return
        with self.tracing.span(f"model_call.{purpose}", "LLM", attrs) as span:
            span.set_attribute("llm.model_name", self.config.agent_model)
            span.set_attribute("llm.provider", "openai")
            span.set_attribute("llm.system", "openai")
            span.set_attribute("input.value", input_text)
            span.set_attribute("input.mime_type", "text/plain")
            yield span

    def run(self, question: str) -> RunRecord:
        messages: list[ChatMessage] = [ChatMessage(role="user", content=question)]
        tool_calls_record: list[ToolCallRecord] = []
        tool_responses_record: list[ToolResponseRecord] = []

        try:
            with self._span(
                "AgentRun", "CHAIN", {"input.value": question, "input.mime_type": "text/plain"}
            ) as run_span:
                if not any(message.role == "system" for message in messages):
                    messages.append(
                        ChatMessage(role="system", content=self.config.system_prompt)
                    )

                for _ in range(self.settings.max_router_calls):
                    reply = self._router_call(messages)
                    if not reply.tool_calls:
                        final_output = reply.content
                        messages.append(
                            ChatMessage(role="assistant", content=final_output)
                        )
                        record = self._build_record(
                            question=question,
                            messages=messages,
                            tool_calls=tool_calls_record,
                            tool_responses=tool_responses_record,
                            final_output=final_output,
                        )
                        if run_span is not None:
                            run_span.set_attribute("output.value", final_output)
                            run_span.set_attribute("output.mime_type", "text/plain")
                            run_span.set_attribute("agent.path_length", record.path_length)
                        return record

                    messages.append(
                        ChatMessage(
                            role="assistant",
                            content=reply.content,
                            tool_calls=list(reply.tool_calls),
                        )
                    )
                    with self._span(
                        "handle_tool_calls",
                        "CHAIN",
                        {
                            "input.value": reply.content or "",
                            "tool_call_count": len(reply.tool_calls),
                        },
                    ):
                        for call in reply.tool_calls:
                            response = self._execute_tool(call.name, call.arguments)
                            tool_calls_record.append(
                                ToolCallRecord(name=call.name, arguments=dict(call.arguments))
                            )
                            tool_responses_record.append(
                                ToolResponseRecord(
                                    tool_name=call.name, tool_response=response
                                )
                            )
                            messages.append(
                                ChatMessage(
                                    role="tool",
                                    content=response,
                                    tool_call_id=call.id,
                                )
                            )
        finally:
            if self.tracing is not None:
                try:
                    self.tracing.flush()
                except Exception:
                    pass

        raise AgentRunError(
            f"Run stopped after {self.settings.max_router_calls} router calls without a final answer"
        )

    def _build_record(
        self,
        *,
        question: str,
        messages: list[ChatMessage],
        tool_calls: list[ToolCallRecord],
        tool_responses: list[ToolResponseRecord],
        final_output: str,
    ) -> RunRecord:
        return RunRecord(
            question=question,
            tool_calls=list(tool_calls),
            tool_responses=list(tool_responses),
            final_output=final_output,
            unchanged_messages=[
                StoredMessage(
                    role=message.role,
                    content=message.content,
                    tool_calls=[
                        MessageToolCall(
                            id=call.id, name=call.name, arguments=dict(call.arguments)
                        )
                        for call in message.tool_calls
                    ],
                    tool_call_id=message.tool_call_id,
                )
                for message in messages
            ],
            path_length=len(messages),
        )

    def _router_call(self, messages: list[ChatMessage]) -> ChatMessage:
        input_text = json.dumps(
            [message.model_dump(mode="json") for message in messages],
            ensure_ascii=False,
        )
        with self._span(
            "router_call",
            "CHAIN",
            {"input.value": input_text, "input.mime_type": "text/plain"},
        ) as router_span:
            with self._llm_call("router", messages, input_text) as span:
                reply = self.provider.chat(
                    list(messages),
                    tools=self.tools,
                    purpose="router",
                    model=self.config.agent_model,
                )
                output_text = reply.content or json.dumps(
                    [call.model_dump(mode="json") for call in reply.tool_calls]
                )
                if span is not None:
                    span.set_attribute("output.value", output_text)
                    span.set_attribute("output.mime_type", "text/plain")
                if router_span is not None:
                    router_span.set_attribute("output.value", output_text)
                    router_span.set_attribute("output.mime_type", "text/plain")
                return reply

    def _execute_tool(self, name: str, arguments: dict[str, Any]) -> str:
        if name == "lookup_sales_data":
            return self.lookup_sales_data(prompt=str(arguments.get("prompt", "")))
        if name == "analyze_sales_data":
            return self.analyze_sales_data(
                data=str(arguments.get("data", "")),
                prompt=str(arguments.get("prompt", "")),
            )
        if name == "generate_visualization":
            return self.generate_visualization(
                data=str(arguments.get("data", "")),
                visualization_goal=str(arguments.get("visualization_goal", "")),
            )
        raise ProviderError(f"unknown tool {name!r}")

    def lookup_sales_data(self, prompt: str) -> str:
        composed = sql_prompt(prompt, self.config.sql_generation_prompt, self.settings.table_name)
        messages = [ChatMessage(role="user", content=composed)]
        input_json = json.dumps({"prompt": prompt}, ensure_ascii=False)
        with self._span("lookup_sales_data", "TOOL", {"input.value": input_json}) as span:
            try:
                with self._llm_call("sql_generation", messages, composed) as llm_span:
                    reply = self.provider.chat(
                        messages,
                        tools=[],
                        purpose="sql_generation",
                        model=self.config.agent_model,
                    )
                    sql = clean_sql(reply.content)
                    if llm_span is not None:
                        llm_span.set_attribute("output.value", reply.content)
                with self._span(
                    "execute_sql_query",
                    "TOOL",
                    {"input.value": sql},
                ) as sql_span:
                    result = self.database.query(sql)
                    if sql_span is not None:
                        sql_span.set_attribute("output.value", result)
                    if span is not None:
                        span.set_attribute("output.value", result)
                    return result
            except Exception as exc:
                response = f"Error accessing data: {exc}"
                if span is not None:
                    span.set_attribute("output.value", response)
                return response

    def analyze_sales_data(self, data: str, prompt: str) -> str:
        composed = analysis_prompt(data, prompt)
        messages = [ChatMessage(role="user", content=composed)]
        input_json = json.dumps({"data": data, "prompt": prompt}, ensure_ascii=False)
        with self._span("analyze_sales_data", "TOOL", {"input.value": input_json}) as span:
            with self._llm_call("analysis", messages, composed) as llm_span:
                reply = self.provider.chat(
                    messages,
                    tools=[],
                    purpose="analysis",
                    model=self.config.agent_model,
                )
                text = reply.content.strip()
                response = text if text else NO_ANALYSIS
                if llm_span is not None:
                    llm_span.set_attribute("output.value", reply.content)
            if span is not None:
                span.set_attribute("output.value", response)
            return response

    def generate_visualization(self, data: str, visualization_goal: str) -> str:
        with self._span(
            "generate_visualization",
            "TOOL",
            {"input.value": json.dumps({"data": data, "visualization_goal": visualization_goal})},
        ):
            config_prompt = visualization_config_prompt(data, visualization_goal)
            with self._span(
                "extract_chart_config",
                "TOOL",
                {"input.value": config_prompt},
            ) as config_span:
                try:
                    with self._llm_call_for_structured(
                        "chart_config", config_prompt, data, visualization_goal
                    ) as llm_span:
                        config = self.provider.structured(
                            prompt=config_prompt,
                            response_model=ChartConfig,
                            purpose="chart_config",
                            context={"data": data, "visualization_goal": visualization_goal},
                            model=self.config.agent_model,
                        )
                        if llm_span is not None:
                            llm_span.set_attribute("output.value", config.model_dump_json())
                except (StructuredOutputError, ValueError, TypeError):
                    config = ChartConfig(
                        chart_type=FALLBACK_CHART_TYPE,
                        x_axis=FALLBACK_X_AXIS,
                        y_axis=FALLBACK_Y_AXIS,
                        title=visualization_goal,
                    )
                self.last_visualization_config = config
                if config_span is not None:
                    config_span.set_attribute("output.value", config.model_dump_json())

            config_json = config.model_dump_json()
            code_prompt = visualization_code_prompt(data, visualization_goal, config_json)
            with self._span(
                "create_chart",
                "TOOL",
                {"input.value": config_json},
            ) as chart_span:
                with self._llm_call_for_plain("chart_code", code_prompt) as llm_span:
                    reply = self.provider.chat(
                        [ChatMessage(role="user", content=code_prompt)],
                        tools=[],
                        purpose="chart_code",
                        model=self.config.agent_model,
                    )
                    code = strip_markdown_fences(reply.content, "python")
                    if llm_span is not None:
                        llm_span.set_attribute("output.value", reply.content)
                if chart_span is not None:
                    chart_span.set_attribute("output.value", code)
                return code

    @contextlib.contextmanager
    def _llm_call_for_structured(
        self, purpose: str, prompt: str, data: str, goal: str
    ) -> Iterator[Any]:
        if self.tracing is None:
            yield None
            return
        with self.tracing.span(
            f"model_call.{purpose}",
            "LLM",
            {
                "llm.model_name": self.config.agent_model,
                "llm.provider": "openai",
                "llm.system": "openai",
                "input.value": prompt,
                "input.mime_type": "text/plain",
            },
        ) as span:
            span.set_attribute("structured.data", data)
            span.set_attribute("structured.visualization_goal", goal)
            yield span

    @contextlib.contextmanager
    def _llm_call_for_plain(self, purpose: str, prompt: str) -> Iterator[Any]:
        if self.tracing is None:
            yield None
            return
        with self.tracing.span(
            f"model_call.{purpose}",
            "LLM",
            {
                "llm.model_name": self.config.agent_model,
                "llm.provider": "openai",
                "llm.system": "openai",
                "input.value": prompt,
                "input.mime_type": "text/plain",
            },
        ) as span:
            yield span

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, TypeVar

from pydantic import BaseModel

from agent_evals.data.datasets import (
    FINAL_ANSWERS,
    OVERALL_QUESTIONS,
    REFERENCE_SQL_BY_QUESTION,
    SIMILAR_QUESTION_TEXTS,
    SIMILAR_REFERENCE_SQL,
    TEST_ONLY_QUESTIONS,
)
from agent_evals.domain.models import (
    ChartConfig,
    ChatMessage,
    JudgeRequest,
    ToolCall,
    ToolDefinition,
)
from agent_evals.errors import ProviderError, StructuredOutputError

StructuredT = TypeVar("StructuredT", bound=BaseModel)

O2_SQL = REFERENCE_SQL_BY_QUESTION["What was the total sales value across all stores?"]
O3_WRONG_SQL = (
    "SELECT Store_Number, SUM(Qty_Sold) AS total_sales_value FROM sales "
    "GROUP BY Store_Number ORDER BY total_sales_value DESC LIMIT 1"
)
UNKNOWN_TOOL_REPLY = "ScriptedProvider has no reply for this request."


@dataclass
class ChatCall:
    purpose: str
    model: str
    messages: list[ChatMessage]
    tools: list[ToolDefinition]
    reply: ChatMessage


@dataclass
class StructuredCall:
    purpose: str
    model: str
    prompt: str
    response_model: str
    context: dict[str, Any]
    reply: BaseModel | None
    error: str | None = None


@dataclass
class JudgeCall:
    request: JudgeRequest
    model: str
    reply: str


@dataclass
class ScriptedProvider:
    """Deterministic stand-in model for the offline tests.

    It is deliberately kept in tests/support and injected through the
    provider factory; production code has no path that selects it.
    """

    agent_model: str = "scripted-agent"
    judge_model: str = "scripted-judge"
    chat_calls: list[ChatCall] = field(default_factory=list)
    structured_calls: list[StructuredCall] = field(default_factory=list)
    judge_calls: list[JudgeCall] = field(default_factory=list)
    forced_judge_reply: str | None = None
    _next_tool_id: int = 0

    def _tool_id(self) -> str:
        self._next_tool_id += 1
        return f"call_{self._next_tool_id}"

    def _call(self, name: str, arguments: dict[str, Any]) -> ToolCall:
        return ToolCall(id=self._tool_id(), name=name, arguments=arguments)  # type: ignore[arg-type]

    def _record_chat(
        self,
        purpose: str,
        messages: list[ChatMessage],
        tools: list[ToolDefinition],
        model: str,
        reply: ChatMessage,
    ) -> ChatMessage:
        self.chat_calls.append(
            ChatCall(
                purpose=purpose,
                model=model,
                messages=[message.model_copy(deep=True) for message in messages],
                tools=list(tools),
                reply=reply,
            )
        )
        return reply

    def chat(
        self,
        messages: list[ChatMessage],
        *,
        tools: list[ToolDefinition],
        purpose: str,
        model: str,
    ) -> ChatMessage:
        if purpose == "router":
            reply = self._router_reply(messages)
        elif purpose == "sql_generation":
            reply = self._sql_reply(messages)
        elif purpose == "analysis":
            reply = self._analysis_reply(messages)
        elif purpose == "chart_code":
            reply = self._chart_code_reply(messages)
        else:
            raise ProviderError(f"ScriptedProvider has no reply for purpose {purpose!r}")
        return self._record_chat(purpose, messages, tools, model, reply)

    def structured(
        self,
        *,
        prompt: str,
        response_model: type[StructuredT],
        purpose: str,
        context: dict[str, Any],
        model: str,
    ) -> StructuredT:
        if purpose != "chart_config":
            raise ProviderError(
                f"ScriptedProvider has no structured reply for purpose {purpose!r}"
            )
        if response_model is not ChartConfig:
            raise ProviderError(f"unexpected structured model {response_model!r}")
        goal = str(context.get("visualization_goal", ""))
        try:
            config = self._chart_config(goal)
        except StructuredOutputError as exc:
            self.structured_calls.append(
                StructuredCall(
                    purpose=purpose,
                    model=model,
                    prompt=prompt,
                    response_model=response_model.__name__,
                    context=dict(context),
                    reply=None,
                    error=str(exc),
                )
            )
            raise
        self.structured_calls.append(
            StructuredCall(
                purpose=purpose,
                model=model,
                prompt=prompt,
                response_model=response_model.__name__,
                context=dict(context),
                reply=config,
            )
        )
        return config  # type: ignore[return-value]

    def judge(self, request: JudgeRequest, *, model: str) -> str:
        if self.forced_judge_reply is not None:
            reply = self.forced_judge_reply
        else:
            reply = self._judge_reply(request)
        self.judge_calls.append(JudgeCall(request=request, model=model, reply=reply))
        return reply

    def _chart_config(self, goal: str) -> ChartConfig:
        if goal == "Make a bar chart of total sales value by store":
            return ChartConfig(
                chart_type="bar",
                x_axis="Store_Number",
                y_axis="Total_Sales",
                title="Total sales value by store",
            )
        if goal == "Draw a line chart of monthly sales value in 2021":
            return ChartConfig(
                chart_type="line",
                x_axis="Month",
                y_axis="Total_Sales",
                title="Monthly sales value in 2021",
            )
        if goal == "odd chart":
            raise StructuredOutputError("ScriptedProvider could not read this chart config")
        raise ProviderError(f"ScriptedProvider has no chart config for goal {goal!r}")

    def _router_reply(self, messages: list[ChatMessage]) -> ChatMessage:
        self._check_tool_replies(messages)
        question = messages[0].content
        router_index = sum(1 for message in messages if message.role == "assistant")

        if question == TEST_ONLY_QUESTIONS["HELLO"]:
            return ChatMessage(role="assistant", content="Hi! Ask me about store sales.")
        if question == "K6":
            raise ProviderError("ScriptedProvider planted provider error for K6")
        if question == TEST_ONLY_QUESTIONS["LOOP"]:
            return ChatMessage(
                role="assistant",
                tool_calls=[
                    self._call("lookup_sales_data", {"prompt": question})
                ],
            )
        if question == TEST_ONLY_QUESTIONS["P"]:
            if router_index == 0:
                return ChatMessage(
                    role="assistant",
                    tool_calls=[
                        self._call("lookup_sales_data", {"prompt": question}),
                        self._call(
                            "analyze_sales_data",
                            {"data": "", "prompt": question},
                        ),
                    ],
                )
            return ChatMessage(role="assistant", content="Done.")
        if question == TEST_ONLY_QUESTIONS["E"]:
            if router_index == 0:
                return ChatMessage(
                    role="assistant",
                    tool_calls=[
                        self._call(
                            "analyze_sales_data",
                            {"data": "x", "prompt": question},
                        )
                    ],
                )
            return ChatMessage(role="assistant", content="Nothing to report.")

        if question in SIMILAR_QUESTION_TEXTS:
            if question == "What's the average basket size in units?":
                raise ProviderError("ScriptedProvider planted provider error for K6")
            if router_index == 0:
                return ChatMessage(
                    role="assistant",
                    tool_calls=[
                        self._call("lookup_sales_data", {"prompt": question})
                    ],
                )
            if router_index == 1 and question == (
                "How many units does a customer buy per transaction on average?"
            ):
                return ChatMessage(
                    role="assistant",
                    tool_calls=[
                        self._call("lookup_sales_data", {"prompt": question})
                    ],
                )
            if router_index in (1, 2):
                return ChatMessage(
                    role="assistant",
                    content="The average is 1.9 units per transaction.",
                )
            raise ProviderError(f"unexpected router step {router_index} for {question!r}")

        if question in {
            "Which product SKU sold the most units?",
            "What was the total sales value across all stores?",
            "Which store had the highest total sales value?",
            "What was the average value of a transaction?",
        }:
            if router_index == 0:
                return ChatMessage(
                    role="assistant",
                    tool_calls=[self._call("lookup_sales_data", {"prompt": question})],
                )
            if router_index == 1:
                return ChatMessage(
                    role="assistant",
                    tool_calls=[
                        self._call(
                            "analyze_sales_data",
                            {"data": self._last_tool_reply(messages), "prompt": question},
                        )
                    ],
                )
            if router_index == 2:
                if question == "Which product SKU sold the most units?":
                    final = "SKU 6200700 sold the most units, 12 in total."
                elif question == "Which store had the highest total sales value?":
                    final = "Store 2970 had the highest total sales value."
                elif question == "What was the average value of a transaction?":
                    final = "The average transaction value was 12.25, at store 6200700."
                else:
                    lookup_reply = self._lookup_reply(messages)
                    if lookup_reply.startswith("Error accessing data:"):
                        final = "I could not retrieve the total sales value because the query failed."
                    else:
                        final = "Total sales value across all stores was 122.50."
                return ChatMessage(role="assistant", content=final)
            raise ProviderError(f"unexpected router step {router_index} for {question!r}")

        if question in {
            "Make a bar chart of total sales value by store",
            "Draw a line chart of monthly sales value in 2021",
        }:
            if router_index == 0:
                return ChatMessage(
                    role="assistant",
                    tool_calls=[self._call("lookup_sales_data", {"prompt": question})],
                )
            if router_index == 1:
                return ChatMessage(
                    role="assistant",
                    tool_calls=[
                        self._call(
                            "generate_visualization",
                            {
                                "data": self._last_tool_reply(messages),
                                "visualization_goal": question,
                            },
                        )
                    ],
                )
            if router_index == 2:
                if question == "Make a bar chart of total sales value by store":
                    text = "Here is the code for a bar chart of total sales value by store:"
                else:
                    text = "Sales went up and down, see chart."
                return ChatMessage(
                    role="assistant",
                    content=text + "\n" + self._last_tool_reply(messages),
                )
            raise ProviderError(f"unexpected router step {router_index} for {question!r}")

        if question == "What share of transactions had a promotion?":
            if router_index == 0:
                return ChatMessage(
                    role="assistant",
                    tool_calls=[
                        self._call(
                            "analyze_sales_data", {"data": "", "prompt": question}
                        )
                    ],
                )
            if router_index == 1:
                return ChatMessage(
                    role="assistant",
                    tool_calls=[self._call("lookup_sales_data", {"prompt": question})],
                )
            if router_index == 2:
                return ChatMessage(
                    role="assistant", content="30% of transactions had a promotion."
                )
            raise ProviderError(f"unexpected router step {router_index} for {question!r}")

        raise ProviderError(f"ScriptedProvider has no router reply for {question!r}")

    def _check_tool_replies(self, messages: list[ChatMessage]) -> None:
        tool_message_ids = {
            message.tool_call_id
            for message in messages
            if message.role == "tool" and message.tool_call_id is not None
        }
        for message in messages:
            if message.role != "assistant":
                continue
            for call in message.tool_calls:
                if call.id not in tool_message_ids:
                    raise ProviderError(f"tool reply missing for {call.id}")

    def _last_tool_reply(self, messages: list[ChatMessage]) -> str:
        replies = [message.content for message in messages if message.role == "tool"]
        if not replies:
            raise ProviderError("ScriptedProvider expected a tool reply before this step")
        return replies[-1]

    def _lookup_reply(self, messages: list[ChatMessage]) -> str:
        lookup_ids = {
            call.id
            for message in messages
            if message.role == "assistant"
            for call in message.tool_calls
            if call.name == "lookup_sales_data"
        }
        replies = [
            message.content
            for message in messages
            if message.role == "tool" and message.tool_call_id in lookup_ids
        ]
        if not replies:
            raise ProviderError("ScriptedProvider expected a lookup reply")
        return replies[0]

    def _sql_reply(self, messages: list[ChatMessage]) -> ChatMessage:
        prompt = messages[-1].content
        question = self._question_in(prompt)
        if question is None:
            raise ProviderError("ScriptedProvider could not find a question in SQL prompt")
        think = "Think before you respond." in prompt
        if question in REFERENCE_SQL_BY_QUESTION:
            sql = REFERENCE_SQL_BY_QUESTION[question]
        elif question in (
            TEST_ONLY_QUESTIONS["P"],
            TEST_ONLY_QUESTIONS["LOOP"],
        ):
            sql = O2_SQL
        else:
            raise ProviderError(f"ScriptedProvider has no SQL for {question!r}")
        if question == "Which product SKU sold the most units?":
            sql = f"```sql\n{sql}\n```"
        elif question == "Which store had the highest total sales value?":
            sql = O3_WRONG_SQL
        elif (
            question == "What was the total sales value across all stores?" and think
        ):
            sql = "Let me think step by step. " + O2_SQL
        return ChatMessage(role="assistant", content=sql)

    def _analysis_reply(self, messages: list[ChatMessage]) -> ChatMessage:
        prompt = messages[-1].content
        data_marker = "Data:\n"
        request_marker = "\n\nRequest: "
        start = prompt.find(data_marker)
        end = prompt.rfind(request_marker)
        if start == -1 or end == -1 or end < start:
            raise ProviderError("ScriptedProvider could not parse the analysis prompt")
        data = prompt[start + len(data_marker) : end]
        question = prompt[end + len(request_marker) :]
        if question == TEST_ONLY_QUESTIONS["E"]:
            return ChatMessage(role="assistant", content="")
        if data == "":
            return ChatMessage(role="assistant", content="No data was provided to analyze.")
        return ChatMessage(role="assistant", content="Analysis: " + data[:40])

    def _chart_code_reply(self, messages: list[ChatMessage]) -> ChatMessage:
        prompt = messages[-1].content
        marker = "Chart configuration: "
        start = prompt.find(marker)
        if start == -1:
            raise ProviderError("ScriptedProvider could not parse chart code prompt")
        start += len(marker)
        end = prompt.find("\n", start)
        config_text = prompt[start:] if end == -1 else prompt[start:end]
        try:
            config = json.loads(config_text)
        except json.JSONDecodeError as exc:
            raise ProviderError(f"ScriptedProvider could not read chart config: {exc}") from exc
        title = config.get("title")
        if title == "Total sales value by store":
            return ChatMessage(
                role="assistant",
                content="```python\nprint(totals_by_store)\n```",
            )
        if title == "Monthly sales value in 2021":
            return ChatMessage(
                role="assistant",
                content=(
                    "```python\n"
                    "months = [11, 12]\n"
                    "values = [78.5, 44.0]\n"
                    "print(list(zip(months, values)))\n"
                    "```"
                ),
            )
        return ChatMessage(role="assistant", content='print("chart")')

    def _question_in(self, prompt: str) -> str | None:
        candidates = list(REFERENCE_SQL_BY_QUESTION)
        candidates.extend(TEST_ONLY_QUESTIONS.values())
        for question in sorted(candidates, key=len, reverse=True):
            if question in prompt:
                return question
        return None

    def _judge_reply(self, request: JudgeRequest) -> str:
        explanation = "Scripted reason."
        if request.kind == "tool_call":
            if request.tool_call is None:
                raise ProviderError("tool call judge request missing tool_call")
            if request.question == "What was the total sales value across all stores?":
                label = "Correct"
            elif (
                request.tool_call.name == "analyze_sales_data"
                and request.tool_call.arguments.get("data") == ""
            ):
                label = "incorrect"
            else:
                label = "correct"
        elif request.kind == "clarity":
            if request.question == "Draw a line chart of monthly sales value in 2021":
                label = "unclear"
            else:
                label = "clear"
        elif request.kind == "entity":
            if request.question == "What was the average value of a transaction?":
                label = "incorrect"
            else:
                label = "correct"
        else:
            raise ProviderError(f"ScriptedProvider has no judge reply for {request.kind!r}")
        return f"{label}\nExplanation: {explanation}"

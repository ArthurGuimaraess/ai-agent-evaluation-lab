from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

ToolName = Literal["lookup_sales_data", "analyze_sales_data", "generate_visualization"]
Role = Literal["system", "user", "assistant", "tool"]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ToolCall(StrictModel):
    id: str = Field(min_length=1)
    name: ToolName
    arguments: dict[str, Any] = Field(default_factory=dict)


class MessageToolCall(StrictModel):
    id: str = Field(min_length=1)
    name: ToolName
    arguments: dict[str, Any] = Field(default_factory=dict)


class ChatMessage(StrictModel):
    role: Role
    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None


class ToolDefinition(StrictModel):
    name: ToolName
    description: str
    parameters: dict[str, Any]


class ChartConfig(StrictModel):
    chart_type: str
    x_axis: str
    y_axis: str
    title: str


class ToolCallRecord(StrictModel):
    name: ToolName
    arguments: dict[str, Any]


class ToolResponseRecord(StrictModel):
    tool_name: str
    tool_response: str


class StoredMessage(StrictModel):
    role: Role
    content: str = ""
    tool_calls: list[MessageToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None


class RunRecord(StrictModel):
    question: str
    tool_calls: list[ToolCallRecord]
    tool_responses: list[ToolResponseRecord]
    final_output: str
    unchanged_messages: list[StoredMessage]
    path_length: int = Field(ge=2)

    @model_validator(mode="after")
    def path_length_matches_messages(self) -> "RunRecord":
        if self.path_length != len(self.unchanged_messages):
            raise ValueError("path_length must equal the number of unchanged_messages")
        return self


class OverallCase(StrictModel):
    question: str = Field(min_length=1)
    sql_generated: str
    sql_result: str


class SimilarQuestionCase(StrictModel):
    question: str = Field(min_length=1)


class VersionOverrides(StrictModel):
    sql_generation_prompt: str | None = None
    system_prompt: str | None = None
    tool_descriptions: dict[str, str] | None = None
    agent_model: str | None = None


class VersionConfig(StrictModel):
    name: str = Field(pattern=r"^[A-Za-z0-9_-]+$")
    overrides: VersionOverrides = Field(default_factory=VersionOverrides)


class AgentConfig(StrictModel):
    name: str
    system_prompt: str
    sql_generation_prompt: str
    tool_descriptions: dict[str, str]
    agent_model: str


class JudgeRequest(StrictModel):
    kind: Literal["tool_call", "clarity", "entity"]
    prompt: str
    question: str
    tool_call: ToolCallRecord | None = None
    final_output: str | None = None
    tool_definitions: list[ToolDefinition] = Field(default_factory=list)


class OverallCaseResult(StrictModel):
    question: str
    scores: dict[str, float]
    failed: bool

    @model_validator(mode="after")
    def scores_are_valid(self) -> "OverallCaseResult":
        if any(not (0.0 <= value <= 1.0) for value in self.scores.values()):
            raise ValueError("every score must be between 0 and 1")
        return self


class OverallResult(StrictModel):
    experiment_name: str
    cases: list[OverallCaseResult]
    means: dict[str, float]

    @model_validator(mode="after")
    def means_are_valid(self) -> "OverallResult":
        if any(not (0.0 <= value <= 1.0) for value in self.means.values()):
            raise ValueError("every mean must be between 0 and 1")
        return self


class PathCaseResult(StrictModel):
    question: str
    path_length: int | None
    failed: bool
    score: float = Field(ge=0, le=1)


class PathResult(StrictModel):
    experiment_name: str
    optimal_path_length: int
    cases: list[PathCaseResult]
    mean: float = Field(ge=0, le=1)


class ResultsFile(StrictModel):
    version: str
    evaluated_at: str
    overall: OverallResult
    path: PathResult

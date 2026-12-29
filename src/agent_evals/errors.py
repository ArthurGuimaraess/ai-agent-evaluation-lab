from __future__ import annotations


class AgentEvalsError(Exception):
    """Base class for expected, user-facing errors."""


class ConfigurationError(AgentEvalsError):
    """Raised when required configuration or credentials are missing."""


class WorkspaceError(AgentEvalsError):
    """Raised when setup data is missing or inconsistent."""


class VersionError(AgentEvalsError):
    """Raised when a version file is missing or invalid."""


class AgentRunError(AgentEvalsError):
    """Raised when an agent run fails or reaches the router-call limit."""


class ProviderError(AgentEvalsError):
    """Raised when a model provider call fails."""


class StructuredOutputError(ProviderError):
    """Raised when a structured model reply cannot be parsed."""


class PhoenixBackendError(AgentEvalsError):
    """Raised when the Phoenix server cannot be reached or started."""


class SQLValidationError(AgentEvalsError):
    """Raised for SQL that is unsafe or not read-only."""


class SQLExecutionError(AgentEvalsError):
    """Raised when a read-only SQL query cannot be executed."""

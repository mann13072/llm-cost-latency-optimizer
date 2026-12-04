"""Provider adapter base types, error taxonomy, and streaming event contract."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Iterator

from llm_optimizer.models import Message, ProviderCapabilities, ToolDefinition


class ProviderError(Exception):
    """Normalized provider failure with retryability and optional partial usage."""

    def __init__(
        self,
        message: str,
        *,
        error_type: str = "server_error",  # "timeout", "rate_limit", "server_error", "disconnect", "bad_request"
        retryable: bool = True,
        partial_usage: dict[str, Any] | None = None,
        provider_request_id: str | None = None,
    ) -> None:
        super().__init__(message)
        self.error_type = error_type
        self.retryable = retryable
        self.partial_usage = partial_usage
        self.provider_request_id = provider_request_id


@dataclass(frozen=True)
class AdapterRequest:
    """Normalized provider call request produced from a pinned policy and built prompt."""

    model: str
    messages: tuple[Message, ...]
    tools: tuple[ToolDefinition, ...]
    max_output_tokens: int
    parameters: dict[str, Any]
    native_prefix_cache: bool
    prefix_hash: str
    estimated_input_tokens: int
    estimated_prefix_tokens: int
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AdapterResponse:
    """Normalized non-streaming provider response."""

    output_text: str
    finish_reason: str
    raw_usage: dict[str, Any] | None
    provider_request_id: str | None = None
    model_revision: str | None = None
    tool_calls: tuple[dict[str, Any], ...] = ()
    visible_output_tokens: int | None = None
    hidden_reasoning_tokens: int | None = None
    tool_output_tokens: int | None = None
    # Optional simulated timing fields (used only by offline simulators when sleep is disabled)
    simulated_ttfc_ms: float | None = None
    simulated_total_ms: float | None = None
    simulated_last_visible_ms: float | None = None


@dataclass(frozen=True)
class StreamEvent:
    """Normalized streaming event separating visible text from non-answer events."""

    kind: str  # "header", "empty_chunk", "tool_event", "visible_text", "usage", "done"
    text: str = ""
    tool_event: dict[str, Any] | None = None
    raw_usage: dict[str, Any] | None = None
    finish_reason: str | None = None
    provider_request_id: str | None = None
    model_revision: str | None = None
    token_count: int | None = None


class ProviderAdapter(ABC):
    """Abstract base class for model provider adapters."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Canonical provider identifier (e.g., 'openai', 'anthropic', 'mock')."""

    @property
    @abstractmethod
    def capabilities(self) -> ProviderCapabilities:
        """Declared provider capabilities for pre-rollout policy validation."""

    @abstractmethod
    def invoke(self, request: AdapterRequest, *, timeout_s: float) -> AdapterResponse:
        """Execute a synchronous non-streaming model call."""

    @abstractmethod
    def stream(self, request: AdapterRequest, *, timeout_s: float) -> Iterator[StreamEvent]:
        """Execute a streaming model call yielding normalized StreamEvents."""

"""Core data models for the LLM cost and latency optimizer."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class TaskStatus(str, Enum):
    OK = "ok"
    ERROR = "error"
    TIMEOUT = "timeout"
    PARTIAL_STREAM_ERROR = "partial_stream_error"


class CacheDisposition(str, Enum):
    DISABLED = "disabled"
    MISS = "miss"
    EXACT_HIT = "exact_hit"
    PREFIX_CACHE_HIT = "prefix_cache_hit"


class UsageCompleteness(str, Enum):
    COMPLETE = "complete"
    INCOMPLETE = "incomplete"
    UNKNOWN = "unknown"


class CanaryVerdict(str, Enum):
    PROMOTE = "promote"
    REJECT_ROLLBACK = "reject_rollback"
    HOLD_INCONCLUSIVE = "hold_inconclusive"


class LatencyMetric(str, Enum):
    TOTAL_TASK_P95 = "total_task_p95"
    TTFA_P95 = "ttfa_p95"
    BATCH_DEADLINE_COMPLETION = "batch_deadline_completion"


class OutageBehavior(str, Enum):
    RECOVERABLE_ERROR = "recoverable_error"
    DEFER = "defer"


@dataclass(frozen=True)
class Message:
    """Provider-neutral conversation message."""

    role: str
    content: str
    cache_control: str | None = None  # e.g., "ephemeral" for prefix caching


@dataclass(frozen=True)
class ToolDefinition:
    """Provider-neutral tool schema definition."""

    name: str
    description: str
    parameters: dict[str, Any]


@dataclass(frozen=True)
class ProviderCapabilities:
    """Capabilities exposed by a provider adapter."""

    streaming: bool = True
    tool_calls: bool = True
    cached_token_reporting: bool = True
    prefix_cache_writes: bool = False


@dataclass(frozen=True)
class CachePermissions:
    """Cache permissions attached to a feature policy."""

    native_prefix_cache: bool = False
    exact_response_cache: bool = False
    exact_cache_ttl_seconds: int = 3600


@dataclass(frozen=True)
class FallbackRule:
    """Fallback target when primary model exhausts retries or hits eligible errors."""

    provider: str
    model: str
    prompt_version: str | None = None
    on_errors: tuple[str, ...] = ("timeout", "rate_limit", "server_error")


@dataclass(frozen=True)
class FeaturePolicy:
    """Versioned execution policy for one application feature."""

    feature_id: str
    policy_version: str
    provider: str
    model: str
    prompt_version: str
    tool_version: str = "none"
    cache_permissions: CachePermissions = field(default_factory=CachePermissions)
    max_output_tokens: int = 512
    deadline_ms: int = 10_000
    retry_budget: int = 1
    parameters: dict[str, Any] = field(default_factory=dict)
    fallback_rules: tuple[FallbackRule, ...] = ()
    requires_streaming: bool = False
    requires_tool_calls: bool = False
    price_version: str = "v1"
    description: str = ""


@dataclass(frozen=True)
class CriticalClassConstraint:
    """Per-class quality guardrail for rare or high-impact input classes."""

    input_class: str
    max_quality_loss: float = 0.01
    min_samples_per_arm: int = 20


@dataclass(frozen=True)
class RoutingRule:
    """Pre-inference routing rule matching signals available before the model call."""

    rule_id: str
    match_signals: dict[str, Any]
    policy_version: str
    description: str = ""


@dataclass(frozen=True)
class CanaryAcceptanceCriteria:
    """Predeclared criteria for promoting a candidate policy."""

    max_quality_loss: float = 0.02  # e.g., 2 percentage points max drop
    p95_latency_budget_ms: float = 1000.0
    min_savings_pct: float = 0.15  # e.g., 15% lower cost per successful task
    min_samples_per_arm: int = 30
    min_outcome_coverage: float = 0.80
    min_cost_coverage: float = 0.90
    quality_confidence_z: float = 1.6448536269514722  # one-sided 95% confidence bound
    latency_metric: LatencyMetric = LatencyMetric.TOTAL_TASK_P95
    max_stream_interruption_rate: float | None = None
    min_deadline_completion_rate: float | None = None
    missing_cost_upper_bound_usd: float | None = None
    critical_classes: tuple[CriticalClassConstraint, ...] = ()


@dataclass(frozen=True)
class CanaryConfig:
    """Live canary configuration comparing control and candidate policies."""

    feature_id: str
    control_policy_version: str
    candidate_policy_version: str
    candidate_traffic_pct: float  # 0.0 to 100.0
    criteria: CanaryAcceptanceCriteria = field(default_factory=CanaryAcceptanceCriteria)
    active: bool = True
    canary_run_id: str = "run_default"
    outcome_definition: str = "default_outcome"
    assignment_unit: str = "task"  # "task" or "conversation"
    maturity_window_seconds: float = 0.0
    eligible_signals: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TaskRecord:
    """Top-level measurement record for one user task."""

    task_id: str
    feature_id: str
    tenant_scope: str
    policy_version: str
    experiment_arm: str
    start_ts: float  # epoch seconds
    end_ts: float | None
    duration_ms: float | None
    status: TaskStatus
    cache_disposition: CacheDisposition
    conversation_id: str | None = None
    input_class: str | None = None
    canary_run_id: str | None = None
    due_ts: float | None = None


@dataclass(frozen=True)
class SpanRecord:
    """Stage or provider attempt span linked to a task."""

    event_id: str
    task_id: str
    parent_span_id: str | None
    attempt_id: str | None
    operation: str  # e.g., "retrieval", "prompt_build", "exact_cache_lookup", "provider_call", "postprocess"
    provider: str | None
    model: str | None
    start_ms: float  # offset from task start using monotonic clock
    end_ms: float
    ttfa_ms: float | None = None  # time to first visible answer from task start
    server_ttfc_ms: float | None = None  # server time to first content from attempt start
    last_visible_ms: float | None = None  # offset from task start when last visible token arrived
    visible_output_tokens: int | None = None
    hidden_reasoning_tokens: int | None = None
    tool_output_tokens: int | None = None
    finish_reason: str | None = None
    retry_or_fallback_reason: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class UsageRecord:
    """Normalized non-overlapping billing usage record for one attempt."""

    event_id: str
    attempt_id: str
    task_id: str
    provider: str
    model: str
    provider_request_id: str | None
    model_revision: str | None
    input_tokens_ordinary: int | None
    input_tokens_cached_read: int | None
    input_tokens_cache_write: int | None
    output_tokens: int | None
    hidden_reasoning_tokens: int | None
    billed_units: dict[str, Any]
    cost_usd: float | None
    currency: str
    price_version: str
    usage_completeness: UsageCompleteness
    observed_at: float | None = None


@dataclass(frozen=True)
class OutcomeRecord:
    """Delayed or immediate quality outcome linked to a task."""

    event_id: str
    task_id: str
    outcome_definition: str
    outcome_version: str
    label_source: str
    success: bool | None  # None represents pending outcome
    observed_at: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CanaryDecision:
    """Structured promotion/rollback decision from a live canary evaluation."""

    feature_id: str
    control_policy_version: str
    candidate_policy_version: str
    verdict: CanaryVerdict
    reasons: tuple[str, ...]
    control_summary: dict[str, Any]
    candidate_summary: dict[str, Any]
    canary_run_id: str | None = None
    segment: str | None = None

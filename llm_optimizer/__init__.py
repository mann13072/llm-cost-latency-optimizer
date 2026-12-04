"""LLM Cost and Latency Optimizer.

Server-side wrapper, policy registry, prompt builder, cache, provider adapters,
trace/cost accounting, bottleneck diagnostics, offline replay, and canary evaluation.
"""

from llm_optimizer.accounting import ModelPricing, PriceBook, compute_usage_cost
from llm_optimizer.cache import ExactResponseCache
from llm_optimizer.diagnostics import (
    CohortMetrics,
    DiagnosticsEngine,
    evaluate_canary,
    evaluate_canary_by_segment,
)
from llm_optimizer.guardrails import DeferredExecutionError, ExecutionGuardrails
from llm_optimizer.models import (
    CacheDisposition,
    CachePermissions,
    CanaryAcceptanceCriteria,
    CanaryConfig,
    CanaryDecision,
    CriticalClassConstraint,
    FeaturePolicy,
    LatencyMetric,
    Message,
    OutageBehavior,
    OutcomeRecord,
    ProviderCapabilities,
    RoutingRule,
    SpanRecord,
    TaskRecord,
    TaskStatus,
    ToolDefinition,
    UsageCompleteness,
    UsageRecord,
)
from llm_optimizer.policy import PolicySelector
from llm_optimizer.prompts import PromptBuilder, PromptTemplate
from llm_optimizer.registry import PolicyRegistry
from llm_optimizer.replay import OfflineReplayer, ReplayExample
from llm_optimizer.store import AsyncTraceRecorder, TraceStore
from llm_optimizer.v1 import (
    TicketClassifierV1Workflow,
    V1ArmReport,
    V1DecisionReport,
    build_v1_decision_report,
    default_v1_ticket_criteria,
)
from llm_optimizer.wrapper import FeatureWrapper

__all__ = [
    "AsyncTraceRecorder",
    "CacheDisposition",
    "CachePermissions",
    "CanaryAcceptanceCriteria",
    "CanaryConfig",
    "CanaryDecision",
    "CohortMetrics",
    "CriticalClassConstraint",
    "DeferredExecutionError",
    "DiagnosticsEngine",
    "ExactResponseCache",
    "ExecutionGuardrails",
    "FeaturePolicy",
    "FeatureWrapper",
    "LatencyMetric",
    "Message",
    "ModelPricing",
    "OfflineReplayer",
    "OutageBehavior",
    "OutcomeRecord",
    "PolicyRegistry",
    "PolicySelector",
    "PriceBook",
    "PromptBuilder",
    "PromptTemplate",
    "ProviderCapabilities",
    "ReplayExample",
    "RoutingRule",
    "SpanRecord",
    "TaskRecord",
    "TaskStatus",
    "TicketClassifierV1Workflow",
    "ToolDefinition",
    "TraceStore",
    "UsageCompleteness",
    "UsageRecord",
    "V1ArmReport",
    "V1DecisionReport",
    "build_v1_decision_report",
    "compute_usage_cost",
    "default_v1_ticket_criteria",
    "evaluate_canary",
    "evaluate_canary_by_segment",
]

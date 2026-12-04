"""Runnable Steps 1-5 ticket-classifier pilot matching the system design specification."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from llm_optimizer.accounting import PriceBook
from llm_optimizer.adapters.base import AdapterRequest
from llm_optimizer.adapters.mock import MockProviderAdapter
from llm_optimizer.cache import ExactResponseCache
from llm_optimizer.diagnostics import BottleneckFinding, CohortMetrics, DiagnosticsEngine, evaluate_canary
from llm_optimizer.models import (
    CachePermissions,
    CanaryConfig,
    CanaryDecision,
    CanaryVerdict,
    FeaturePolicy,
    Message,
)
from llm_optimizer.policy import PolicySelector
from llm_optimizer.prompts import PromptBuilder, PromptTemplate
from llm_optimizer.registry import PolicyRegistry
from llm_optimizer.replay import OfflineReplayer, ReplayExample, ReplayReport
from llm_optimizer.store import AsyncTraceRecorder, TraceStore
from llm_optimizer.v1 import V1DecisionReport, build_v1_decision_report, default_v1_ticket_criteria
from llm_optimizer.wrapper import FeatureWrapper, TaskClock

# Long static classification guidelines (~420 tokens) so prefix caching has measurable impact
STATIC_RUBRIC = (
    "You are a support ticket router. Classify each incoming ticket into exactly one queue: "
    "billing, technical, account, or shipping. Return JSON {\"queue\": \"<name>\"}.\n"
    "Rules:\n"
    "- billing: invoices, refunds, duplicate charges, credit card failures, VAT receipts, plan pricing, "
    "proration disputes, subscription renewal charges, enterprise PO billing, and chargebacks.\n"
    "- technical: API 5xx errors, SDK exceptions, webhook signature failures, timeout diagnostics, "
    "SSL certificate issues, rate limit headers, latency regressions, and integration bugs.\n"
    "- account: SSO/SAML configuration, password resets, MFA lockouts, seat permissions, role changes, "
    "organization ownership transfers, audit log access, and workspace deletion requests.\n"
    "- shipping: physical hardware delivery delays, carrier tracking numbers, customs holds, "
    "damaged parcels, warehouse return labels, and address corrections before dispatch.\n"
    "Always pick the single primary queue that owns first-response resolution. "
    "If a ticket mentions a billing error caused by a seat change, route to billing if a refund or invoice "
    "adjustment is requested, otherwise route to account. "
    "If a ticket mentions a hardware terminal failing to connect after delivery, route to technical; "
    "if the parcel has not arrived or is damaged in transit, route to shipping. "
    "Do not include explanations outside the JSON object. Keep output concise and valid JSON."
)

SAMPLE_TICKETS: list[tuple[str, str, str]] = [
    ("billing", "We were charged twice on invoice #8821 for our annual renewal.", "billing"),
    ("billing", "Please send an updated VAT receipt for our April enterprise payment.", "billing"),
    ("billing", "Credit card payment failed during upgrade and we need a refund.", "billing"),
    ("billing", "Need proration breakdown for 15 seats added mid-cycle on our invoice.", "billing"),
    ("technical", "Webhook endpoint receives 502 errors and invalid HMAC signatures.", "technical"),
    ("technical", "Python SDK throws SSL handshake timeout on production API calls.", "technical"),
    ("technical", "Seeing sudden 429 rate limit spikes despite staying under quota.", "technical"),
    ("technical", "GraphQL query latency jumped after yesterday's deployment.", "technical"),
    ("account", "User is locked out of MFA after replacing their phone.", "account"),
    ("account", "Need to configure Okta SAML SSO for our European workspace.", "account"),
    ("account", "Please transfer organization owner role to our new admin.", "account"),
    ("account", "Audit log export button is missing for compliance role members.", "account"),
    ("shipping", "Hardware reader parcel has been stuck in customs for four days.", "shipping"),
    ("shipping", "Need a return shipping label for a damaged terminal box.", "shipping"),
    ("shipping", "Carrier tracking number shows delivered but warehouse never received it.", "shipping"),
    ("shipping", "Update delivery street address before tomorrow's hardware dispatch.", "shipping"),
]


def build_ticket_prompt_builder() -> PromptBuilder:
    builder = PromptBuilder()

    # Baseline template: places variable ticket_id/timestamp inside system message (breaks prefix reuse)
    def _render_v1(inp: dict[str, Any], native_prefix_cache: bool) -> tuple[list[Message], list]:
        sys_text = (
            f"Ticket ID: {inp['ticket_id']} | Tenant: {inp['tenant_scope']}\n"
            f"{STATIC_RUBRIC}"
        )
        return (
            [
                Message(role="system", content=sys_text),
                Message(role="user", content=f"Customer message: {inp['text']}"),
            ],
            [],
        )

    # Optimized template: keeps static rubric at the front with cache_control, moves variable fields to user message
    def _render_v2(inp: dict[str, Any], native_prefix_cache: bool) -> tuple[list[Message], list]:
        cache_ctrl = "ephemeral" if native_prefix_cache else None
        user_text = (
            f"Ticket ID: {inp['ticket_id']}\n"
            f"Customer message: {inp['text']}"
        )
        return (
            [
                Message(role="system", content=STATIC_RUBRIC, cache_control=cache_ctrl),
                Message(role="user", content=user_text),
            ],
            [],
        )

    builder.register(PromptTemplate(prompt_version="ticket_v1_dynamic_prefix", render_fn=_render_v1, stable_prefix=False))
    builder.register(PromptTemplate(prompt_version="ticket_v2_stable_prefix", render_fn=_render_v2, stable_prefix=True))
    return builder


def _mock_ticket_classifier_response(request: AdapterRequest) -> str:
    """Deterministic keyword-based classifier with realistic model accuracy difference."""
    user_text = next((m.content.lower() for m in reversed(request.messages) if m.role == "user"), "")
    if any(w in user_text for w in ("invoice", "vat", "refund", "charged", "proration", "payment")):
        predicted = "billing"
    elif any(w in user_text for w in ("webhook", "sdk", "ssl", "429", "latency", "502", "api")):
        predicted = "technical"
    elif any(w in user_text for w in ("mfa", "saml", "sso", "owner", "audit", "role", "locked")):
        predicted = "account"
    elif any(w in user_text for w in ("parcel", "shipping", "carrier", "delivery", "customs", "terminal")):
        predicted = "shipping"
    else:
        predicted = "technical"

    # Deterministic small error rate (~2% on gpt-4o, ~3% on gpt-4o-mini) so quality metrics are realistic
    digest = hashlib.sha256(f"{request.model}:{user_text}".encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:2], "big") % 100
    if request.model == "gpt-4o" and bucket < 2:
        predicted = "technical" if predicted != "technical" else "account"
    elif request.model == "gpt-4o-mini" and bucket < 3:
        predicted = "technical" if predicted != "technical" else "account"

    return json.dumps({"queue": predicted})


def evaluate_ticket_output(output_text: str, expected_queue: str) -> bool:
    try:
        parsed = json.loads(output_text)
        return parsed.get("queue") == expected_queue
    except Exception:
        return False


def generate_ticket_dataset(count: int, *, prefix: str = "tkt") -> list[ReplayExample]:
    examples: list[ReplayExample] = []
    for i in range(count):
        cls_name, text, expected = SAMPLE_TICKETS[i % len(SAMPLE_TICKETS)]
        examples.append(
            ReplayExample(
                example_id=f"{prefix}_{i:04d}",
                tenant_scope=f"tenant_{i % 3}",
                feature_input={
                    "ticket_id": f"{prefix}_{i:04d}",
                    "tenant_scope": f"tenant_{i % 3}",
                    "text": f"{text} (ref #{i})",
                },
                expected_label=expected,
                input_class=cls_name,
            )
        )
    return examples


@dataclass(frozen=True)
class PilotReport:
    """Complete output of Steps 1-5 for the ticket_classifier pilot (simulated mock traffic)."""

    data_source: str
    step2_single_trace: dict[str, Any]
    step3_baseline_metrics: CohortMetrics
    step3_bottlenecks: tuple[BottleneckFinding, ...]
    step4_replay: ReplayReport
    step5_canary_decision: CanaryDecision
    step5_v1_report: V1DecisionReport
    active_policy_after_decision: str
    previous_approved_policy: str | None


def run_ticket_classifier_pilot(
    db_dir: str | Path | None = None,
    *,
    apply_decision: bool = False,
) -> PilotReport:
    """Execute Steps 1-5 on simulated mock traffic for the ticket_classifier reference workflow.

    Reviewing the decision is the default (apply_decision=False). Pass apply_decision=True
    to explicitly apply the reviewed verdict to the policy registry.
    """
    trace_db = str(Path(db_dir) / "traces.db") if db_dir else ":memory:"
    reg_db = str(Path(db_dir) / "registry.db") if db_dir else ":memory:"
    if db_dir:
        Path(db_dir).mkdir(parents=True, exist_ok=True)

    feature_id = "ticket_classifier"
    price_book = PriceBook.default()
    prompt_builder = build_ticket_prompt_builder()

    # Step 1: Define pilot policies and predeclared acceptance criteria
    baseline_policy = FeaturePolicy(
        feature_id=feature_id,
        policy_version="v1_baseline_gpt4o",
        provider="mock",
        model="gpt-4o",
        prompt_version="ticket_v1_dynamic_prefix",
        cache_permissions=CachePermissions(native_prefix_cache=False, exact_response_cache=False),
        max_output_tokens=64,
        deadline_ms=5000,
        retry_budget=1,
        description="Original production configuration (gpt-4o, dynamic system prompt, no caching).",
    )
    candidate_prefix_policy = FeaturePolicy(
        feature_id=feature_id,
        policy_version="v2_gpt4o_prefix_cache",
        provider="mock",
        model="gpt-4o",
        prompt_version="ticket_v2_stable_prefix",
        cache_permissions=CachePermissions(native_prefix_cache=True, exact_response_cache=False),
        max_output_tokens=64,
        deadline_ms=5000,
        retry_budget=1,
        description="Same model (gpt-4o) with stable prefix and native prefix caching enabled.",
    )
    candidate_mini_policy = FeaturePolicy(
        feature_id=feature_id,
        policy_version="v3_gpt4o_mini_prefix_cache",
        provider="mock",
        model="gpt-4o-mini",
        prompt_version="ticket_v2_stable_prefix",
        cache_permissions=CachePermissions(native_prefix_cache=True, exact_response_cache=False),
        max_output_tokens=64,
        deadline_ms=5000,
        retry_budget=1,
        description="Cheaper fixed model (gpt-4o-mini) with stable prefix and native prefix caching.",
    )
    criteria = default_v1_ticket_criteria()

    registry = PolicyRegistry(reg_db)
    adapter = MockProviderAdapter(
        response_fn=_mock_ticket_classifier_response,
        simulate_timing_without_sleep=True,
    )
    registry.register_policy(baseline_policy, capabilities=adapter.capabilities, activate=True)
    registry.register_policy(candidate_prefix_policy, capabilities=adapter.capabilities)
    registry.register_policy(candidate_mini_policy, capabilities=adapter.capabilities)

    store = TraceStore(trace_db)
    recorder = AsyncTraceRecorder(store)
    cache = ExactResponseCache(":memory:")
    selector = PolicySelector(registry=registry, default_policies={feature_id: baseline_policy})
    wrapper = FeatureWrapper(
        policy_selector=selector,
        prompt_builder=prompt_builder,
        adapters={"mock": adapter},
        recorder=recorder,
        price_book=price_book,
        exact_cache=cache,
    )

    # Step 2: Trace one real task end to end (with a simulated retrieval span)
    first_ex = generate_ticket_dataset(1, prefix="step2")[0]

    def _retrieval_hook(tid: str, clock: TaskClock) -> None:
        with wrapper.stage_span(task_id=tid, clock=clock, operation="retrieval", simulated_ms=25.0):
            pass

    step2_res = wrapper.execute(
        feature_id=feature_id,
        tenant_scope=first_ex.tenant_scope,
        feature_input=first_ex.feature_input,
        task_id="step2_trace_0001",
        input_class=first_ex.input_class,
        pre_call_hook=_retrieval_hook,
    )
    step2_ok = evaluate_ticket_output(step2_res.output_text, first_ex.expected_label)
    wrapper.record_outcome(
        task_id=step2_res.task_id,
        outcome_definition="reviewer_confirmed_queue",
        outcome_version="v1",
        label_source="support_reviewer",
        success=step2_ok,
    )
    recorder.flush()

    step2_spans = store.get_spans_for_task(step2_res.task_id)
    step2_usage = store.get_usage_for_task(step2_res.task_id)
    step2_summary = {
        "task_id": step2_res.task_id,
        "policy_version": step2_res.policy_version,
        "output_text": step2_res.output_text,
        "expected_label": first_ex.expected_label,
        "outcome_success": step2_ok,
        "duration_ms": step2_res.duration_ms,
        "spans": [
            {"operation": s.operation, "start_ms": s.start_ms, "end_ms": s.end_ms, "attempt_id": s.attempt_id}
            for s in step2_spans
        ],
        "usage": [
            {
                "attempt_id": u.attempt_id,
                "ordinary_in": u.input_tokens_ordinary,
                "cached_read": u.input_tokens_cached_read,
                "cache_write": u.input_tokens_cache_write,
                "output": u.output_tokens,
                "cost_usd": u.cost_usd,
                "completeness": u.usage_completeness.value,
            }
            for u in step2_usage
        ],
    }

    # Step 3: Establish the baseline on representative traffic
    baseline_dataset = generate_ticket_dataset(60, prefix="base")
    for ex in baseline_dataset:
        res = wrapper.execute(
            feature_id=feature_id,
            tenant_scope=ex.tenant_scope,
            feature_input=ex.feature_input,
            task_id=f"live_{ex.example_id}",
            input_class=ex.input_class,
            pre_call_hook=_retrieval_hook,
        )
        wrapper.record_outcome(
            task_id=res.task_id,
            outcome_definition="reviewer_confirmed_queue",
            outcome_version="v1",
            label_source="support_reviewer",
            success=evaluate_ticket_output(res.output_text, ex.expected_label),
        )
    recorder.flush()

    diag = DiagnosticsEngine(store)
    baseline_metrics = diag.cohort_metrics(
        feature_id=feature_id,
        policy_version=baseline_policy.policy_version,
        experiment_arm="baseline",
    )
    bottlenecks = tuple(diag.diagnose_bottlenecks(baseline_metrics))

    # Step 4: Paired offline replay comparing one change at a time
    replay_dataset = generate_ticket_dataset(48, prefix="rpl")
    replayer = OfflineReplayer(
        prompt_builder=prompt_builder,
        adapter_factory=lambda: {
            "mock": MockProviderAdapter(
                response_fn=_mock_ticket_classifier_response,
                simulate_timing_without_sleep=True,
            )
        },
        price_book=price_book,
    )
    replay_report = replayer.run(
        dataset=replay_dataset,
        baseline_policy=baseline_policy,
        candidate_policies=[candidate_prefix_policy, candidate_mini_policy],
        evaluator=evaluate_ticket_output,
    )

    # Step 5: Live 50/50 canary between baseline (control) and winning candidate (v3_gpt4o_mini_prefix_cache)
    canary_cfg = CanaryConfig(
        feature_id=feature_id,
        control_policy_version=baseline_policy.policy_version,
        candidate_policy_version=candidate_mini_policy.policy_version,
        candidate_traffic_pct=50.0,
        criteria=criteria,
        active=True,
        canary_run_id="pilot_ticket_classifier_run_1",
        outcome_definition="reviewer_confirmed_queue",
        assignment_unit="task",  # V1 contract: one independently assigned ticket
    )
    registry.start_canary(canary_cfg, candidate_capabilities=adapter.capabilities)

    canary_dataset = generate_ticket_dataset(1400, prefix="can")
    for ex in canary_dataset:
        res = wrapper.execute(
            feature_id=feature_id,
            tenant_scope=ex.tenant_scope,
            feature_input=ex.feature_input,
            task_id=f"canary_{ex.example_id}",
            input_class=ex.input_class,
            pre_call_hook=_retrieval_hook,
        )
        wrapper.record_outcome(
            task_id=res.task_id,
            outcome_definition="reviewer_confirmed_queue",
            outcome_version="v1",
            label_source="support_reviewer",
            success=evaluate_ticket_output(res.output_text, ex.expected_label),
        )
    recorder.flush()
    cutoff_ts = time.time()

    control_metrics = diag.cohort_metrics(
        feature_id=feature_id,
        policy_version=baseline_policy.policy_version,
        experiment_arm="control",
        canary_run_id=canary_cfg.canary_run_id,
        outcome_definition=canary_cfg.outcome_definition,
        as_of_ts=cutoff_ts,
        aggregation_unit=canary_cfg.assignment_unit,
    )
    candidate_metrics = diag.cohort_metrics(
        feature_id=feature_id,
        policy_version=candidate_mini_policy.policy_version,
        experiment_arm="candidate",
        canary_run_id=canary_cfg.canary_run_id,
        outcome_definition=canary_cfg.outcome_definition,
        as_of_ts=cutoff_ts,
        aggregation_unit=canary_cfg.assignment_unit,
    )
    decision = evaluate_canary(
        control_metrics,
        candidate_metrics,
        criteria,
        canary_run_id=canary_cfg.canary_run_id,
    )

    applied = False
    if apply_decision:
        if decision.verdict == CanaryVerdict.PROMOTE:
            registry.promote_canary(feature_id, expected_run_id=canary_cfg.canary_run_id)
            applied = True
        elif decision.verdict == CanaryVerdict.REJECT_ROLLBACK:
            registry.reject_canary(feature_id, expected_run_id=canary_cfg.canary_run_id)
            applied = True

    v1_report = build_v1_decision_report(
        canary=canary_cfg,
        control=control_metrics,
        candidate=candidate_metrics,
        decision=decision,
        observation_cutoff_ts=cutoff_ts,
        data_source="simulated_mock",
        applied=applied,
    )

    active_after = registry.get_active_policy(feature_id).policy_version
    prev_after = registry.get_previous_approved_version(feature_id)

    recorder.close()
    cache.close()
    store.close()
    registry.close()

    return PilotReport(
        data_source="simulated_mock",
        step2_single_trace=step2_summary,
        step3_baseline_metrics=baseline_metrics,
        step3_bottlenecks=bottlenecks,
        step4_replay=replay_report,
        step5_canary_decision=decision,
        step5_v1_report=v1_report,
        active_policy_after_decision=active_after,
        previous_approved_policy=prev_after,
    )

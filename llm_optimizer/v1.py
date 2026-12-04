"""V1 release workflow for support ticket classifier policy evaluation (plan.md).

Provides the 5-step operator workflow:
1. Register the comparison (baseline, candidate, eligibility, protected classes, thresholds).
2. Verify one ticket end-to-end and run paired offline replay.
3. Run one canary with per-ticket assignment, billing reconciliation, and reviewer labels.
4. Read one reproducible decision report at an explicit observation cutoff (review-only default).
5. Explicitly apply the reviewed decision scoped to the same run ID and eligible population.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable

from llm_optimizer.accounting import PriceBook, compute_usage_cost, normalize_provider_usage
from llm_optimizer.adapters.base import ProviderAdapter
from llm_optimizer.cache import ExactResponseCache
from llm_optimizer.diagnostics import (
    CohortMetrics,
    DiagnosticsEngine,
    evaluate_canary,
    newcombe_wilson_quality_loss_upper_bound,
)
from llm_optimizer.guardrails import ExecutionGuardrails
from llm_optimizer.models import (
    CanaryAcceptanceCriteria,
    CanaryConfig,
    CanaryDecision,
    CanaryVerdict,
    CriticalClassConstraint,
    FeaturePolicy,
    LatencyMetric,
    UsageCompleteness,
    UsageRecord,
)
from llm_optimizer.policy import PolicySelector
from llm_optimizer.prompts import PromptBuilder
from llm_optimizer.registry import PolicyRegistry
from llm_optimizer.replay import OfflineReplayer, ReplayExample, ReplayReport
from llm_optimizer.store import AsyncTraceRecorder, TraceStore
from llm_optimizer.wrapper import FeatureWrapper, TaskClock, TaskResult


def default_v1_ticket_criteria(
    *,
    protected_classes: tuple[CriticalClassConstraint, ...] = (),
    missing_cost_upper_bound_usd: float | None = None,
) -> CanaryAcceptanceCriteria:
    """Return the V1 initial acceptance thresholds from plan.md."""
    return CanaryAcceptanceCriteria(
        max_quality_loss=0.02,  # at most 2 percentage points (one-sided 95% upper bound)
        p95_latency_budget_ms=900.0,  # end-to-end p95 <= 900 ms
        min_savings_pct=0.20,  # at least 20% lower cost per correct ticket
        min_samples_per_arm=40,  # at least 40 mature tickets per arm
        min_outcome_coverage=0.90,  # at least 90% outcome coverage
        min_cost_coverage=0.95,  # at least 95% cost coverage
        quality_confidence_z=1.6448536269514722,  # one-sided 95%
        latency_metric=LatencyMetric.TOTAL_TASK_P95,
        missing_cost_upper_bound_usd=missing_cost_upper_bound_usd,
        critical_classes=protected_classes,
    )


@dataclass(frozen=True)
class V1ArmReport:
    """Product-contract metrics for one arm (control or candidate) at the cutoff."""

    policy_version: str
    mature_tickets: int
    immature_pending_tickets: int
    labeled_tickets: int
    pending_labels: int
    correct_tickets: int
    missing_cost_tickets: int
    outcome_coverage: float
    cost_coverage: float
    total_cost_usd: float
    cost_per_correct_ticket_usd: float | None
    accuracy: float | None
    p95_latency_ms: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_version": self.policy_version,
            "mature_tickets": self.mature_tickets,
            "immature_pending_tickets": self.immature_pending_tickets,
            "labeled_tickets": self.labeled_tickets,
            "pending_labels": self.pending_labels,
            "correct_tickets": self.correct_tickets,
            "missing_cost_tickets": self.missing_cost_tickets,
            "outcome_coverage": round(self.outcome_coverage, 4),
            "cost_coverage": round(self.cost_coverage, 4),
            "total_cost_usd": round(self.total_cost_usd, 6),
            "cost_per_correct_ticket_usd": (
                round(self.cost_per_correct_ticket_usd, 6)
                if self.cost_per_correct_ticket_usd is not None
                else None
            ),
            "accuracy": round(self.accuracy, 4) if self.accuracy is not None else None,
            "p95_latency_ms": self.p95_latency_ms,
        }


@dataclass(frozen=True)
class V1DecisionReport:
    """Product-contract V1 decision output for one named run and observation cutoff."""

    run_id: str
    feature_id: str
    data_source: str  # "simulated_mock" or "live_production"
    eligible_signals: dict[str, Any]
    observation_cutoff_ts: float
    maturity_window_seconds: float
    outcome_definition: str
    control: V1ArmReport
    candidate: V1ArmReport
    cost_savings_pct: float | None
    quality_loss_pct_points: float | None
    quality_loss_upper_bound_pct_points: float | None
    verdict: CanaryVerdict
    reasons: tuple[str, ...]
    applied: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "feature_id": self.feature_id,
            "data_source": self.data_source,
            "eligible_signals": dict(self.eligible_signals),
            "observation_cutoff_ts": self.observation_cutoff_ts,
            "maturity_window_seconds": self.maturity_window_seconds,
            "outcome_definition": self.outcome_definition,
            "control": self.control.to_dict(),
            "candidate": self.candidate.to_dict(),
            "cost_savings_pct": round(self.cost_savings_pct, 4) if self.cost_savings_pct is not None else None,
            "quality_loss_pct_points": (
                round(self.quality_loss_pct_points, 3) if self.quality_loss_pct_points is not None else None
            ),
            "quality_loss_upper_bound_pct_points": (
                round(self.quality_loss_upper_bound_pct_points, 3)
                if self.quality_loss_upper_bound_pct_points is not None
                else None
            ),
            "verdict": self.verdict.value,
            "reasons": list(self.reasons),
            "applied": self.applied,
        }


def _arm_report(metrics: CohortMetrics) -> V1ArmReport:
    return V1ArmReport(
        policy_version=metrics.policy_version,
        mature_tickets=metrics.task_count,
        immature_pending_tickets=metrics.immature_pending_tasks,
        labeled_tickets=metrics.labeled_outcomes,
        pending_labels=max(0, metrics.task_count - metrics.labeled_outcomes),
        correct_tickets=metrics.successful_tasks,
        missing_cost_tickets=metrics.missing_cost_tasks,
        outcome_coverage=metrics.outcome_coverage,
        cost_coverage=metrics.cost_coverage,
        total_cost_usd=metrics.total_cost_usd,
        cost_per_correct_ticket_usd=metrics.cost_per_successful_task_usd,
        accuracy=metrics.success_rate,
        p95_latency_ms=metrics.total_task_ms.p95,
    )


def build_v1_decision_report(
    *,
    canary: CanaryConfig,
    control: CohortMetrics,
    candidate: CohortMetrics,
    decision: CanaryDecision,
    observation_cutoff_ts: float,
    data_source: str,
    applied: bool = False,
) -> V1DecisionReport:
    """Construct the V1 product-contract decision report from evaluated cohorts."""
    savings_pct: float | None = None
    if (
        control.cost_per_successful_task_usd is not None
        and candidate.cost_per_successful_task_usd is not None
        and control.cost_per_successful_task_usd > 0
    ):
        savings_pct = (
            control.cost_per_successful_task_usd - candidate.cost_per_successful_task_usd
        ) / control.cost_per_successful_task_usd

    q_loss_pp: float | None = None
    q_upper_pp: float | None = None
    if (
        control.success_rate is not None
        and candidate.success_rate is not None
        and control.labeled_outcomes > 0
        and candidate.labeled_outcomes > 0
    ):
        q_loss_pp = (control.success_rate - candidate.success_rate) * 100.0
        q_upper_pp = (
            newcombe_wilson_quality_loss_upper_bound(
                control.successful_tasks,
                control.labeled_outcomes,
                candidate.successful_tasks,
                candidate.labeled_outcomes,
                z=canary.criteria.quality_confidence_z,
            )
            * 100.0
        )

    return V1DecisionReport(
        run_id=canary.canary_run_id,
        feature_id=canary.feature_id,
        data_source=data_source,
        eligible_signals=dict(canary.eligible_signals),
        observation_cutoff_ts=observation_cutoff_ts,
        maturity_window_seconds=canary.maturity_window_seconds,
        outcome_definition=canary.outcome_definition,
        control=_arm_report(control),
        candidate=_arm_report(candidate),
        cost_savings_pct=savings_pct,
        quality_loss_pct_points=q_loss_pp,
        quality_loss_upper_bound_pct_points=q_upper_pp,
        verdict=decision.verdict,
        reasons=decision.reasons,
        applied=applied,
    )


class TicketClassifierV1Workflow:
    """Operator-facing V1 workflow for ticket classification policy evaluation."""

    def __init__(
        self,
        *,
        feature_id: str,
        registry: PolicyRegistry,
        store: TraceStore,
        prompt_builder: PromptBuilder,
        adapters: dict[str, ProviderAdapter],
        default_policy: FeaturePolicy,
        price_book: PriceBook | None = None,
        exact_cache: ExactResponseCache | None = None,
        guardrails: ExecutionGuardrails | None = None,
    ) -> None:
        self.feature_id = feature_id
        self.registry = registry
        self.store = store
        self.price_book = price_book or PriceBook.default()
        self.recorder = AsyncTraceRecorder(store)
        self.selector = PolicySelector(registry=registry, default_policies={feature_id: default_policy})
        self.wrapper = FeatureWrapper(
            policy_selector=self.selector,
            prompt_builder=prompt_builder,
            adapters=adapters,
            recorder=self.recorder,
            price_book=self.price_book,
            exact_cache=exact_cache,
            guardrails=guardrails,
        )
        self._prompt_builder = prompt_builder
        self._adapters = adapters

    def close(self) -> None:
        self.recorder.close()

    # Step 1: Register comparison
    def register_comparison(
        self,
        *,
        run_id: str,
        baseline_policy: FeaturePolicy,
        candidate_policy: FeaturePolicy,
        eligible_signals: dict[str, Any] | None = None,
        candidate_traffic_pct: float = 50.0,
        outcome_definition: str = "reviewer_confirmed_queue",
        maturity_window_seconds: float = 0.0,
        criteria: CanaryAcceptanceCriteria | None = None,
        activate_baseline: bool = True,
        start_immediately: bool = False,
    ) -> CanaryConfig:
        base_adapter = self._adapters.get(baseline_policy.provider)
        cand_adapter = self._adapters.get(candidate_policy.provider)
        self.registry.register_policy(
            baseline_policy,
            capabilities=base_adapter.capabilities if base_adapter else None,
            activate=activate_baseline,
        )
        self.registry.register_policy(
            candidate_policy,
            capabilities=cand_adapter.capabilities if cand_adapter else None,
            activate=False,
        )
        cfg = CanaryConfig(
            feature_id=self.feature_id,
            control_policy_version=baseline_policy.policy_version,
            candidate_policy_version=candidate_policy.policy_version,
            candidate_traffic_pct=candidate_traffic_pct,
            criteria=criteria or default_v1_ticket_criteria(),
            active=start_immediately,
            canary_run_id=run_id,
            outcome_definition=outcome_definition,
            assignment_unit="task",  # V1 contract: one independently assigned ticket
            maturity_window_seconds=maturity_window_seconds,
            eligible_signals=dict(eligible_signals or {}),
        )
        if start_immediately:
            self.registry.start_canary(
                cfg,
                candidate_capabilities=cand_adapter.capabilities if cand_adapter else None,
            )
        return cfg

    # Step 2: Paired offline replay
    def run_paired_replay(
        self,
        *,
        dataset: list[ReplayExample],
        baseline_policy: FeaturePolicy,
        candidate_policies: list[FeaturePolicy],
        evaluator: Callable[[str, Any], bool],
        adapter_factory: Callable[[], dict[str, ProviderAdapter]],
    ) -> ReplayReport:
        replayer = OfflineReplayer(
            prompt_builder=self._prompt_builder,
            adapter_factory=adapter_factory,
            price_book=self.price_book,
        )
        return replayer.run(
            dataset=dataset,
            baseline_policy=baseline_policy,
            candidate_policies=candidate_policies,
            evaluator=evaluator,
        )

    # Step 3: Start canary, classify tickets, reconcile billing, ingest reviewer labels
    def start_canary(self, config: CanaryConfig) -> None:
        cand_pol = self.registry.get_policy(config.feature_id, config.candidate_policy_version)
        cand_adapter = self._adapters.get(cand_pol.provider)
        self.registry.start_canary(
            CanaryConfig(
                feature_id=config.feature_id,
                control_policy_version=config.control_policy_version,
                candidate_policy_version=config.candidate_policy_version,
                candidate_traffic_pct=config.candidate_traffic_pct,
                criteria=config.criteria,
                active=True,
                canary_run_id=config.canary_run_id,
                outcome_definition=config.outcome_definition,
                assignment_unit="task",
                maturity_window_seconds=config.maturity_window_seconds,
                eligible_signals=config.eligible_signals,
            ),
            candidate_capabilities=cand_adapter.capabilities if cand_adapter else None,
        )

    def classify_ticket(
        self,
        *,
        ticket_id: str,
        tenant_scope: str,
        ticket_input: dict[str, Any],
        request_signals: dict[str, Any] | None = None,
        input_class: str | None = None,
        start_ts: float | None = None,
        pre_call_hook: Callable[[str, TaskClock], dict[str, Any] | None] | None = None,
    ) -> TaskResult:
        return self.wrapper.execute(
            feature_id=self.feature_id,
            tenant_scope=tenant_scope,
            feature_input=ticket_input,
            task_id=ticket_id,
            input_class=input_class,
            request_signals=request_signals,
            start_ts=start_ts,
            pre_call_hook=pre_call_hook,
        )

    def ingest_reviewer_label(
        self,
        *,
        ticket_id: str,
        is_correct: bool | None,
        outcome_definition: str = "reviewer_confirmed_queue",
        outcome_version: str = "v1",
        label_source: str = "support_reviewer",
        metadata: dict[str, Any] | None = None,
        event_id: str | None = None,
        observed_at: float | None = None,
    ) -> None:
        self.wrapper.record_outcome(
            task_id=ticket_id,
            outcome_definition=outcome_definition,
            outcome_version=outcome_version,
            label_source=label_source,
            success=is_correct,
            metadata=metadata,
            event_id=event_id,
            observed_at=observed_at,
        )

    def ingest_billing_reconciliation(
        self,
        *,
        attempt_id: str,
        task_id: str,
        provider: str,
        model: str,
        raw_usage: dict[str, Any],
        provider_request_id: str | None = None,
        model_revision: str | None = None,
        price_version: str = "v1",
        event_id: str | None = None,
        observed_at: float | None = None,
    ) -> UsageRecord:
        """Reconcile an attempt's billing record from an authoritative provider usage export."""
        self.recorder.wait_for_task(task_id)
        norm = normalize_provider_usage(provider, raw_usage, partial=False)
        pricing = self.price_book.get(price_version, provider, model)
        cost_usd, completeness = compute_usage_cost(norm, pricing)
        rec = UsageRecord(
            event_id=event_id or f"recon_{attempt_id}",
            attempt_id=attempt_id,
            task_id=task_id,
            provider=provider,
            model=model,
            provider_request_id=provider_request_id,
            model_revision=model_revision,
            input_tokens_ordinary=norm.input_tokens_ordinary,
            input_tokens_cached_read=norm.input_tokens_cached_read,
            input_tokens_cache_write=norm.input_tokens_cache_write,
            output_tokens=norm.output_tokens,
            hidden_reasoning_tokens=norm.hidden_reasoning_tokens,
            billed_units=dict(raw_usage),
            cost_usd=cost_usd,
            currency=pricing.currency if pricing else "USD",
            price_version=price_version,
            usage_completeness=completeness if pricing else UsageCompleteness.UNKNOWN,
            observed_at=time.time() if observed_at is None else observed_at,
        )
        self.store.reconcile_usage(rec)
        return rec

    # Step 4: Read one reproducible decision (review-only default)
    def evaluate_run(
        self,
        run_id: str,
        *,
        as_of_ts: float | None = None,
        data_source: str = "live_production",
    ) -> V1DecisionReport:
        self.recorder.flush()
        canary = self.registry.get_canary_run(run_id)
        if canary is None:
            raise KeyError(f"Canary run not found: '{run_id}'")
        cutoff = time.time() if as_of_ts is None else as_of_ts
        diag = DiagnosticsEngine(self.store)
        ctrl = diag.cohort_metrics(
            feature_id=canary.feature_id,
            policy_version=canary.control_policy_version,
            experiment_arm="control",
            canary_run_id=canary.canary_run_id,
            outcome_definition=canary.outcome_definition,
            maturity_window_seconds=canary.maturity_window_seconds,
            as_of_ts=cutoff,
            aggregation_unit=canary.assignment_unit,
        )
        cand = diag.cohort_metrics(
            feature_id=canary.feature_id,
            policy_version=canary.candidate_policy_version,
            experiment_arm="candidate",
            canary_run_id=canary.canary_run_id,
            outcome_definition=canary.outcome_definition,
            maturity_window_seconds=canary.maturity_window_seconds,
            as_of_ts=cutoff,
            aggregation_unit=canary.assignment_unit,
        )
        decision = evaluate_canary(ctrl, cand, canary.criteria, canary_run_id=canary.canary_run_id)
        return build_v1_decision_report(
            canary=canary,
            control=ctrl,
            candidate=cand,
            decision=decision,
            observation_cutoff_ts=cutoff,
            data_source=data_source,
            applied=False,
        )

    # Step 5: Explicit reviewed decision application scoped to the same run ID & population
    def apply_decision(self, report: V1DecisionReport) -> V1DecisionReport:
        if report.verdict == CanaryVerdict.PROMOTE:
            self.registry.promote_canary(report.feature_id, expected_run_id=report.run_id)
            applied = True
        elif report.verdict == CanaryVerdict.REJECT_ROLLBACK:
            self.registry.reject_canary(report.feature_id, expected_run_id=report.run_id)
            applied = True
        else:
            applied = False

        return V1DecisionReport(
            run_id=report.run_id,
            feature_id=report.feature_id,
            data_source=report.data_source,
            eligible_signals=report.eligible_signals,
            observation_cutoff_ts=report.observation_cutoff_ts,
            maturity_window_seconds=report.maturity_window_seconds,
            outcome_definition=report.outcome_definition,
            control=report.control,
            candidate=report.candidate,
            cost_savings_pct=report.cost_savings_pct,
            quality_loss_pct_points=report.quality_loss_pct_points,
            quality_loss_upper_bound_pct_points=report.quality_loss_upper_bound_pct_points,
            verdict=report.verdict,
            reasons=report.reasons,
            applied=applied,
        )

"""Tests for missing-data sensitivity, maturity windows, canary runs, workload-fit routing,
conversation grouping, tool-event side-effect safety, and shared outage guardrails.
"""

from __future__ import annotations

import threading
import time
import unittest

from llm_optimizer.adapters.base import AdapterRequest, ProviderError, StreamEvent
from llm_optimizer.adapters.mock import MockProviderAdapter
from llm_optimizer.diagnostics import (
    CohortMetrics,
    DiagnosticsEngine,
    DistributionStats,
    evaluate_canary,
    evaluate_canary_by_segment,
)
from llm_optimizer.guardrails import DeferredExecutionError, ExecutionGuardrails
from llm_optimizer.models import (
    CacheDisposition,
    CanaryAcceptanceCriteria,
    CanaryConfig,
    CanaryVerdict,
    CriticalClassConstraint,
    FallbackRule,
    FeaturePolicy,
    LatencyMetric,
    Message,
    OutageBehavior,
    OutcomeRecord,
    RoutingRule,
    SpanRecord,
    TaskRecord,
    TaskStatus,
    UsageCompleteness,
    UsageRecord,
)
from llm_optimizer.policy import PolicySelector
from llm_optimizer.prompts import PromptBuilder, PromptTemplate
from llm_optimizer.registry import PolicyRegistry
from llm_optimizer.store import AsyncTraceRecorder, TraceStore
from llm_optimizer.wrapper import FeatureWrapper


def _make_prompt_builder() -> PromptBuilder:
    pb = PromptBuilder()
    pb.register(
        PromptTemplate(
            prompt_version="p1",
            render_fn=lambda inp, _cache: ([Message(role="user", content=inp["text"])], []),
        )
    )
    return pb


def _cohort(
    *,
    policy_version: str,
    arm: str,
    n: int,
    successes: int,
    total_cost: float,
    missing_cost: int = 0,
    max_task_cost: float = 0.01,
    p95_ms: float = 200.0,
    ttfa_p95_ms: float = 120.0,
    stream_interruption_rate: float = 0.0,
    deadline_completion_rate: float = 1.0,
    quality_by_input_class: dict | None = None,
) -> CohortMetrics:
    dist = DistributionStats(n, p95_ms * 0.7, p95_ms, None)
    ttfa = DistributionStats(n, ttfa_p95_ms * 0.7, ttfa_p95_ms, None)
    return CohortMetrics(
        feature_id="f1",
        policy_version=policy_version,
        experiment_arm=arm,
        task_count=n,
        completed_tasks=n,
        error_tasks=0,
        labeled_outcomes=n,
        pending_outcomes=0,
        successful_tasks=successes,
        outcome_coverage=1.0,
        success_rate=successes / n if n > 0 else None,
        cost_complete_tasks=n - missing_cost,
        cost_coverage=(n - missing_cost) / n if n > 0 else 0.0,
        total_cost_usd=total_cost,
        cost_per_successful_task_usd=(total_cost / successes) if successes > 0 else None,
        avg_attempts_per_task=1.0,
        retry_spend_usd=0.0,
        retry_spend_fraction=0.0,
        exact_cache_hits=0,
        exact_cache_hit_rate=0.0,
        cached_input_fraction=0.0,
        total_task_ms=dist,
        critical_path_ms=dist,
        ttfa_ms=ttfa,
        server_ttfc_ms=ttfa,
        pre_call_ms=DistributionStats(n, 10.0, 15.0, None),
        visible_gen_tok_per_s=DistributionStats(n, 50.0, 60.0, None),
        stage_median_ms={"provider_call": 150.0},
        quality_by_input_class=quality_by_input_class or {},
        median_input_tokens=200.0,
        rate_limit_or_retry_attempts=0,
        missing_cost_tasks=missing_cost,
        max_observed_task_cost_usd=max_task_cost,
        stream_interruption_rate=stream_interruption_rate,
        deadline_completion_rate=deadline_completion_rate,
    )


class MissingDataAndMaturityTests(unittest.TestCase):
    def test_missing_cost_sensitivity_holds_when_fallback_bills_erase_savings(self) -> None:
        # 100 successful tasks in each arm:
        # Baseline = $1.00 ($0.01/task). Candidate = $0.72 across 90 tasks, 10 missing fallback bills.
        # At $0.04 upper bound per missing fallback bill, candidate worst-case = $1.12 (+12% cost).
        ctrl = _cohort(policy_version="v1", arm="control", n=100, successes=100, total_cost=1.00)
        cand = _cohort(
            policy_version="v2",
            arm="candidate",
            n=100,
            successes=100,
            total_cost=0.72,
            missing_cost=10,
            max_task_cost=0.04,
        )
        criteria = CanaryAcceptanceCriteria(
            min_savings_pct=0.15,
            min_cost_coverage=0.90,
            max_quality_loss=0.05,
            missing_cost_upper_bound_usd=0.04,
        )
        decision = evaluate_canary(ctrl, cand, criteria)
        self.assertEqual(decision.verdict, CanaryVerdict.HOLD_INCONCLUSIVE)
        self.assertTrue(any("Missing billing sensitivity" in r for r in decision.reasons))

    def test_maturity_window_excludes_immature_tasks_as_pending(self) -> None:
        store = TraceStore(":memory:")
        now = 1_000_000.0
        window_48h = 48 * 3600.0

        # 2 mature tasks (60h old) and 2 immature tasks (10h old)
        for idx, age_h in enumerate([60, 60, 10, 10]):
            tid = f"t_{idx}"
            store.upsert_task(
                TaskRecord(
                    task_id=tid,
                    feature_id="f1",
                    tenant_scope="ten",
                    policy_version="v1",
                    experiment_arm="control",
                    start_ts=now - age_h * 3600.0,
                    end_ts=now - age_h * 3600.0 + 0.2,
                    duration_ms=200.0,
                    status=TaskStatus.OK,
                    cache_disposition=CacheDisposition.DISABLED,
                )
            )
            store.record_usage(
                UsageRecord(
                    event_id=f"u_{idx}",
                    attempt_id=f"a_{idx}",
                    task_id=tid,
                    provider="mock",
                    model="gpt-4o",
                    provider_request_id=None,
                    model_revision=None,
                    input_tokens_ordinary=100,
                    input_tokens_cached_read=0,
                    input_tokens_cache_write=0,
                    output_tokens=20,
                    hidden_reasoning_tokens=0,
                    billed_units={},
                    cost_usd=0.001,
                    currency="USD",
                    price_version="v1",
                    usage_completeness=UsageCompleteness.COMPLETE,
                )
            )
            store.record_outcome(
                OutcomeRecord(
                    event_id=f"o_{idx}",
                    task_id=tid,
                    outcome_definition="rev",
                    outcome_version="v1",
                    label_source="reviewer",
                    success=True,
                    observed_at=now,
                )
            )

        metrics = DiagnosticsEngine(store).cohort_metrics(
            feature_id="f1",
            policy_version="v1",
            experiment_arm="control",
            maturity_window_seconds=window_48h,
            as_of_ts=now,
        )
        self.assertEqual(metrics.task_count, 2)
        self.assertEqual(metrics.immature_pending_tasks, 2)
        store.close()

    def test_canary_run_ids_isolate_repeated_experiments(self) -> None:
        reg = PolicyRegistry(":memory:")
        store = TraceStore(":memory:")
        recorder = AsyncTraceRecorder(store)
        adapter = MockProviderAdapter()
        v1 = FeaturePolicy("f1", "v1", "mock", "gpt-4o", "p1")
        v2 = FeaturePolicy("f1", "v2", "mock", "gpt-4o-mini", "p1")
        reg.register_policy(v1, activate=True)
        reg.register_policy(v2)

        wrapper = FeatureWrapper(
            policy_selector=PolicySelector(reg, {"f1": v1}),
            prompt_builder=_make_prompt_builder(),
            adapters={"mock": adapter},
            recorder=recorder,
        )

        reg.start_canary(CanaryConfig("f1", "v1", "v2", 50.0, canary_run_id="run_alpha"))
        wrapper.execute(feature_id="f1", tenant_scope="t1", feature_input={"text": "a"}, task_id="t_alpha")

        reg.start_canary(CanaryConfig("f1", "v1", "v2", 50.0, canary_run_id="run_beta"))
        wrapper.execute(feature_id="f1", tenant_scope="t1", feature_input={"text": "b"}, task_id="t_beta")
        recorder.flush()

        self.assertIsNotNone(reg.get_canary_run("run_alpha"))
        self.assertIsNotNone(reg.get_canary_run("run_beta"))
        self.assertFalse(reg.get_canary_run("run_alpha").active)
        self.assertTrue(reg.get_canary_run("run_beta").active)

        self.assertEqual([t.task_id for t in store.get_tasks(canary_run_id="run_alpha")], ["t_alpha"])
        self.assertEqual([t.task_id for t in store.get_tasks(canary_run_id="run_beta")], ["t_beta"])

        recorder.close()
        store.close()
        reg.close()


class WorkloadFitPolicyTests(unittest.TestCase):
    def test_critical_class_guardrail_rejects_even_when_aggregate_passes(self) -> None:
        # Urgent is 2% of traffic (20 / 1000). Candidate fails 10/20 urgent tickets (50% loss),
        # while overall quality loss is only 1.0% (within 2.0% aggregate margin).
        ctrl = _cohort(
            policy_version="v1",
            arm="control",
            n=1000,
            successes=990,
            total_cost=1.0,
            quality_by_input_class={
                "routine": {"count": 980, "successes": 970, "success_rate": 970 / 980},
                "urgent": {"count": 20, "successes": 20, "success_rate": 1.0},
            },
        )
        cand = _cohort(
            policy_version="v2",
            arm="candidate",
            n=1000,
            successes=980,
            total_cost=0.1,
            quality_by_input_class={
                "routine": {"count": 980, "successes": 970, "success_rate": 970 / 980},
                "urgent": {"count": 20, "successes": 10, "success_rate": 0.5},
            },
        )
        criteria = CanaryAcceptanceCriteria(
            max_quality_loss=0.02,
            min_savings_pct=0.20,
            critical_classes=(CriticalClassConstraint("urgent", max_quality_loss=0.01, min_samples_per_arm=20),),
        )
        dec = evaluate_canary(ctrl, cand, criteria)
        self.assertEqual(dec.verdict, CanaryVerdict.REJECT_ROLLBACK)
        self.assertTrue(any("Critical class 'urgent'" in r for r in dec.reasons))

    def test_segment_canary_and_pre_inference_routing(self) -> None:
        store = TraceStore(":memory:")
        reg = PolicyRegistry(":memory:")
        v1 = FeaturePolicy("tickets", "v1", "mock", "gpt-4o", "p1")
        v2 = FeaturePolicy("tickets", "v2", "mock", "gpt-4o-mini", "p1")
        reg.register_policy(v1, activate=True)
        reg.register_policy(v2)

        canary = CanaryConfig(
            feature_id="tickets",
            control_policy_version="v1",
            candidate_policy_version="v2",
            candidate_traffic_pct=50.0,
            canary_run_id="run_seg_1",
            outcome_definition="queue",
            criteria=CanaryAcceptanceCriteria(
                max_quality_loss=0.02,
                min_samples_per_arm=30,
                min_savings_pct=0.20,
            ),
        )

        def _seed(seg: str, arm: str, pol: str, count: int, successes: int, cost: float) -> None:
            for i in range(count):
                tid = f"{seg}_{arm}_{i}"
                store.upsert_task(
                    TaskRecord(
                        task_id=tid,
                        feature_id="tickets",
                        tenant_scope="t1",
                        policy_version=pol,
                        experiment_arm=arm,
                        start_ts=1000.0 + i,
                        end_ts=1000.2 + i,
                        duration_ms=150.0,
                        status=TaskStatus.OK,
                        cache_disposition=CacheDisposition.DISABLED,
                        input_class=seg,
                        canary_run_id="run_seg_1",
                    )
                )
                store.record_usage(
                    UsageRecord(
                        event_id=f"u_{tid}",
                        attempt_id=f"a_{tid}",
                        task_id=tid,
                        provider="mock",
                        model="gpt-4o" if pol == "v1" else "gpt-4o-mini",
                        provider_request_id=None,
                        model_revision=None,
                        input_tokens_ordinary=200,
                        input_tokens_cached_read=0,
                        input_tokens_cache_write=0,
                        output_tokens=20,
                        hidden_reasoning_tokens=0,
                        billed_units={},
                        cost_usd=cost,
                        currency="USD",
                        price_version="v1",
                        usage_completeness=UsageCompleteness.COMPLETE,
                    )
                )
                store.record_outcome(
                    OutcomeRecord(
                        event_id=f"o_{tid}",
                        task_id=tid,
                        outcome_definition="queue",
                        outcome_version="v1",
                        label_source="reviewer",
                        success=(i < successes),
                        observed_at=1001.0 + i,
                    )
                )

        # routine_billing: 150/150 in both arms -> PROMOTE
        _seed("routine_billing", "control", "v1", 150, 150, 0.001)
        _seed("routine_billing", "candidate", "v2", 150, 150, 0.0001)
        # urgent: candidate drops to 80% -> REJECT_ROLLBACK
        _seed("urgent", "control", "v1", 40, 40, 0.001)
        _seed("urgent", "candidate", "v2", 40, 32, 0.0001)
        # german: only 12 labeled tasks -> HOLD_INCONCLUSIVE
        _seed("german", "control", "v1", 12, 12, 0.001)
        _seed("german", "candidate", "v2", 12, 12, 0.0001)

        decisions = evaluate_canary_by_segment(store, canary)
        self.assertEqual(decisions["routine_billing"].verdict, CanaryVerdict.PROMOTE)
        self.assertEqual(decisions["urgent"].verdict, CanaryVerdict.REJECT_ROLLBACK)
        self.assertEqual(decisions["german"].verdict, CanaryVerdict.HOLD_INCONCLUSIVE)

        # Apply pre-inference routing rules based on segment decisions
        reg.set_routing_rules(
            "tickets",
            [
                RoutingRule("keep_urgent_baseline", {"priority": "urgent"}, "v1"),
                RoutingRule("routine_billing_mini", {"segment": "routine_billing"}, "v2"),
            ],
        )
        selector = PolicySelector(reg, {"tickets": v1})
        self.assertEqual(
            selector.select("tickets", task_id="x1", request_signals={"priority": "urgent"}).policy.policy_version,
            "v1",
        )
        self.assertEqual(
            selector.select("tickets", task_id="x2", request_signals={"segment": "routine_billing"}).policy.policy_version,
            "v2",
        )
        store.close()
        reg.close()

    def test_streaming_ttfa_and_batch_deadline_metrics(self) -> None:
        ctrl = _cohort(policy_version="v1", arm="control", n=200, successes=200, total_cost=1.0, ttfa_p95_ms=200.0)
        # Chat candidate has fast total_task_ms (200ms) but slow TTFA (900ms > 300ms budget)
        chat_cand = _cohort(
            policy_version="v2",
            arm="candidate",
            n=200,
            successes=200,
            total_cost=0.2,
            p95_ms=200.0,
            ttfa_p95_ms=900.0,
            stream_interruption_rate=0.05,
        )
        chat_criteria = CanaryAcceptanceCriteria(
            latency_metric=LatencyMetric.TTFA_P95,
            p95_latency_budget_ms=300.0,
            max_stream_interruption_rate=0.01,
        )
        chat_dec = evaluate_canary(ctrl, chat_cand, chat_criteria)
        self.assertEqual(chat_dec.verdict, CanaryVerdict.REJECT_ROLLBACK)
        self.assertTrue(any("TTFA p95" in r for r in chat_dec.reasons))
        self.assertTrue(any("stream interruption rate" in r for r in chat_dec.reasons))

        # Batch candidate misses deadline completion rate
        batch_cand = _cohort(
            policy_version="v2",
            arm="candidate",
            n=200,
            successes=200,
            total_cost=0.2,
            deadline_completion_rate=0.92,
        )
        batch_criteria = CanaryAcceptanceCriteria(
            latency_metric=LatencyMetric.BATCH_DEADLINE_COMPLETION,
            min_deadline_completion_rate=0.98,
        )
        batch_dec = evaluate_canary(ctrl, batch_cand, batch_criteria)
        self.assertEqual(batch_dec.verdict, CanaryVerdict.REJECT_ROLLBACK)
        self.assertTrue(any("deadline completion rate" in r for r in batch_dec.reasons))

    def test_conversation_unit_grouping_catches_followup_retries(self) -> None:
        store = TraceStore(":memory:")
        # Conversation 1 has 3 follow-up turns costing $0.002 each ($0.006 total) -> 1 resolved conversation
        for turn in range(3):
            tid = f"conv1_turn_{turn}"
            store.upsert_task(
                TaskRecord(
                    task_id=tid,
                    feature_id="chat",
                    tenant_scope="t1",
                    policy_version="v_cheap",
                    experiment_arm="candidate",
                    start_ts=1000.0 + turn,
                    end_ts=1000.1 + turn,
                    duration_ms=100.0,
                    status=TaskStatus.OK,
                    cache_disposition=CacheDisposition.DISABLED,
                    conversation_id="conv_1",
                )
            )
            store.record_usage(
                UsageRecord(
                    event_id=f"u_{tid}",
                    attempt_id=f"a_{tid}",
                    task_id=tid,
                    provider="mock",
                    model="gpt-4o-mini",
                    provider_request_id=None,
                    model_revision=None,
                    input_tokens_ordinary=100,
                    input_tokens_cached_read=0,
                    input_tokens_cache_write=0,
                    output_tokens=20,
                    hidden_reasoning_tokens=0,
                    billed_units={},
                    cost_usd=0.002,
                    currency="USD",
                    price_version="v1",
                    usage_completeness=UsageCompleteness.COMPLETE,
                )
            )
        store.record_outcome(
            OutcomeRecord(
                event_id="o_conv1",
                task_id="conv1_turn_2",
                outcome_definition="resolved",
                outcome_version="v1",
                label_source="user",
                success=True,
                observed_at=1005.0,
            )
        )

        metrics = DiagnosticsEngine(store).cohort_metrics(
            feature_id="chat",
            policy_version="v_cheap",
            experiment_arm="candidate",
            aggregation_unit="conversation",
        )
        self.assertEqual(metrics.task_count, 1)  # 1 conversation, not 3 turns
        self.assertAlmostEqual(metrics.cost_per_successful_task_usd, 0.006, places=6)
        store.close()


class SideEffectAndOutageGuardrailTests(unittest.TestCase):
    def test_disconnect_after_tool_call_creates_exactly_one_ticket(self) -> None:
        """Concrete acceptance test: disconnect after a tool call creates exactly one ticket."""

        class ToolThenDisconnectAdapter(MockProviderAdapter):
            def stream(self, request: AdapterRequest, *, timeout_s: float):
                self.call_count += 1
                yield StreamEvent(kind="header", provider_request_id=f"req_{self.call_count}")
                yield StreamEvent(kind="tool_event", tool_event={"name": "create_ticket", "ticket": "T-1"})
                if self.call_count == 1:
                    raise ProviderError(
                        "disconnect after tool event",
                        error_type="disconnect",
                        retryable=True,
                        partial_usage={"input_tokens_ordinary": 80, "output_tokens": 12},
                    )
                yield StreamEvent(kind="visible_text", text="Ticket created.")
                yield StreamEvent(kind="done", finish_reason="stop")

        store = TraceStore(":memory:")
        recorder = AsyncTraceRecorder(store)
        adapter = ToolThenDisconnectAdapter()
        pol = FeaturePolicy("support", "v1", "mock", "gpt-4o", "p1", retry_budget=2)
        wrapper = FeatureWrapper(
            policy_selector=PolicySelector(None, {"support": pol}),
            prompt_builder=_make_prompt_builder(),
            adapters={"mock": adapter},
            recorder=recorder,
        )

        # Case 1: Without idempotency key -> MUST NOT retry after tool_event; exactly 1 ticket created
        created_tickets: list[str] = []
        with self.assertRaises(ProviderError):
            for ev in wrapper.stream(
                feature_id="support",
                tenant_scope="t1",
                feature_input={"text": "open ticket"},
                task_id="t_tool_once",
            ):
                if ev.kind == "tool_event":
                    created_tickets.append(ev.tool_event["ticket"])

        recorder.flush()
        self.assertEqual(len(created_tickets), 1)
        self.assertEqual(adapter.call_count, 1)
        self.assertEqual(store.get_tasks(feature_id="support")[0].status, TaskStatus.PARTIAL_STREAM_ERROR)

        # Case 2: With explicit idempotency key + idempotent downstream handler -> retry allowed, still 1 ticket
        adapter2 = ToolThenDisconnectAdapter()
        wrapper2 = FeatureWrapper(
            policy_selector=PolicySelector(None, {"support": pol}),
            prompt_builder=_make_prompt_builder(),
            adapters={"mock": adapter2},
            recorder=recorder,
        )
        idempotent_tickets: dict[str, str] = {}
        idem_key = "idem_ticket_001"
        events = list(
            wrapper2.stream(
                feature_id="support",
                tenant_scope="t1",
                feature_input={"text": "open ticket"},
                task_id="t_tool_idem",
                idempotency_key=idem_key,
                allow_tool_replay_with_idempotency_key=True,
            )
        )
        for ev in events:
            if ev.kind == "tool_event":
                idempotent_tickets.setdefault(idem_key, ev.tool_event["ticket"])

        self.assertEqual(len(idempotent_tickets), 1)
        self.assertEqual(adapter2.call_count, 2)

        recorder.close()
        store.close()

    def test_shared_fallback_spend_ceiling_and_outage_behaviors(self) -> None:
        store = TraceStore(":memory:")
        recorder = AsyncTraceRecorder(store)
        adapter = MockProviderAdapter()

        # Ceiling of $0.00001 -> first fallback spends ~$0.000005, second hits ceiling
        guardrails = ExecutionGuardrails(
            feature_fallback_spend_ceiling_usd={
                "interactive_chat": 0.000001,
                "batch_extract": 0.000001,
            },
            feature_outage_behavior={
                "interactive_chat": OutageBehavior.RECOVERABLE_ERROR,
                "batch_extract": OutageBehavior.DEFER,
            },
        )
        # Pre-record spend at ceiling to test immediate enforcement
        guardrails.record_fallback_spend("interactive_chat", 0.000002)
        guardrails.record_fallback_spend("batch_extract", 0.000002)

        p_chat = FeaturePolicy(
            "interactive_chat",
            "v1",
            "mock",
            "gpt-4o",
            "p1",
            retry_budget=0,
            fallback_rules=(FallbackRule("mock", "gpt-4o-mini"),),
        )
        p_batch = FeaturePolicy(
            "batch_extract",
            "v1",
            "mock",
            "gpt-4o",
            "p1",
            retry_budget=0,
            fallback_rules=(FallbackRule("mock", "gpt-4o-mini"),),
        )
        wrapper = FeatureWrapper(
            policy_selector=PolicySelector(None, {"interactive_chat": p_chat, "batch_extract": p_batch}),
            prompt_builder=_make_prompt_builder(),
            adapters={"mock": adapter},
            recorder=recorder,
            guardrails=guardrails,
        )

        # Interactive feature returns recoverable ProviderError
        adapter.inject_faults([ProviderError("503", error_type="server_error", retryable=True)])
        with self.assertRaises(ProviderError) as ctx:
            wrapper.execute(feature_id="interactive_chat", tenant_scope="t1", feature_input={"text": "hi"})
        self.assertEqual(ctx.exception.error_type, "fallback_budget_exhausted")

        # Batch feature raises DeferredExecutionError so worker can defer work
        adapter.inject_faults([ProviderError("503", error_type="server_error", retryable=True)])
        with self.assertRaises(DeferredExecutionError) as dctx:
            wrapper.execute(feature_id="batch_extract", tenant_scope="t1", feature_input={"text": "doc"})
        self.assertEqual(dctx.exception.reason, "fallback_spend_ceiling")

        recorder.close()
        store.close()

    def test_provider_concurrency_limit_blocks_overflow(self) -> None:
        guardrails = ExecutionGuardrails(
            provider_max_concurrency={"mock": 1},
            feature_outage_behavior={"batch_f": OutageBehavior.DEFER},
        )
        entered = threading.Event()
        release = threading.Event()

        def _hold_slot() -> None:
            with guardrails.acquire_provider_slot("mock", feature_id="interactive_f"):
                entered.set()
                release.wait(timeout=2.0)

        t = threading.Thread(target=_hold_slot)
        t.start()
        self.assertTrue(entered.wait(timeout=1.0))

        try:
            with self.assertRaises(ProviderError) as ctx:
                with guardrails.acquire_provider_slot("mock", feature_id="interactive_f"):
                    pass
            self.assertEqual(ctx.exception.error_type, "concurrency_limited")

            with self.assertRaises(DeferredExecutionError) as dctx:
                with guardrails.acquire_provider_slot("mock", feature_id="batch_f"):
                    pass
            self.assertEqual(dctx.exception.reason, "provider_concurrency_limit")
        finally:
            release.set()
            t.join(timeout=2.0)


if __name__ == "__main__":
    unittest.main()

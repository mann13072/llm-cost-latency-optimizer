"""Regression tests for release safety, due-time metrics, fallback reservation,
outcome/maturity scoping, missing-cost defaults, SQLite migrations, and assignment/idempotency.
"""

from __future__ import annotations

import json
import sqlite3
import tempfile
import threading
import time
import unittest
from pathlib import Path

from llm_optimizer.adapters.base import AdapterRequest, ProviderError, StreamEvent
from llm_optimizer.adapters.mock import MockProviderAdapter
from llm_optimizer.diagnostics import (
    CohortMetrics,
    DiagnosticsEngine,
    DistributionStats,
    evaluate_canary,
)
from llm_optimizer.guardrails import ExecutionGuardrails
from llm_optimizer.models import (
    CacheDisposition,
    CanaryAcceptanceCriteria,
    CanaryConfig,
    CanaryVerdict,
    FallbackRule,
    FeaturePolicy,
    Message,
    OutageBehavior,
    OutcomeRecord,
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


def _pb() -> PromptBuilder:
    pb = PromptBuilder()
    pb.register(
        PromptTemplate(
            prompt_version="p1",
            render_fn=lambda inp, _c: ([Message(role="user", content=inp["text"])], []),
        )
    )
    return pb


class ReleaseSafetyTests(unittest.TestCase):
    def test_stale_decision_for_canary_a_cannot_promote_canary_b(self) -> None:
        reg = PolicyRegistry(":memory:")
        v1 = FeaturePolicy("f1", "v1", "mock", "gpt-4o", "p1")
        v2 = FeaturePolicy("f1", "v2", "mock", "gpt-4o-mini", "p1")
        v3 = FeaturePolicy("f1", "v3", "mock", "gpt-4o-mini", "p1")
        reg.register_policy(v1, activate=True)
        reg.register_policy(v2)
        reg.register_policy(v3)

        reg.start_canary(CanaryConfig("f1", "v1", "v2", 50.0, canary_run_id="run_A"))
        reg.start_canary(CanaryConfig("f1", "v1", "v3", 50.0, canary_run_id="run_B"))

        # Submitting run_A's promotion decision while run_B is active MUST fail and leave run_B untouched
        with self.assertRaises(ValueError):
            reg.promote_canary("f1", expected_run_id="run_A")

        self.assertEqual(reg.get_active_policy("f1").policy_version, "v1")
        active_canary = reg.get_active_canary("f1")
        self.assertIsNotNone(active_canary)
        self.assertEqual(active_canary.canary_run_id, "run_B")
        reg.close()

    def test_promoting_billing_only_canary_updates_only_billing_routing_rule(self) -> None:
        reg = PolicyRegistry(":memory:")
        v1 = FeaturePolicy("tickets", "v1", "mock", "gpt-4o", "p1")
        v2 = FeaturePolicy("tickets", "v2", "mock", "gpt-4o-mini", "p1")
        reg.register_policy(v1, activate=True)
        reg.register_policy(v2)

        reg.start_canary(
            CanaryConfig(
                feature_id="tickets",
                control_policy_version="v1",
                candidate_policy_version="v2",
                candidate_traffic_pct=50.0,
                canary_run_id="run_billing_only",
                eligible_signals={"segment": "billing"},
            )
        )
        reg.promote_canary("tickets", expected_run_id="run_billing_only")

        # Feature-wide default MUST remain v1
        self.assertEqual(reg.get_active_policy("tickets").policy_version, "v1")
        selector = PolicySelector(reg, {"tickets": v1})
        # Billing ticket routes to v2
        self.assertEqual(
            selector.select("tickets", task_id="t1", request_signals={"segment": "billing"}).policy.policy_version,
            "v2",
        )
        # Unrelated shipping ticket stays on v1 baseline
        self.assertEqual(
            selector.select("tickets", task_id="t2", request_signals={"segment": "shipping"}).policy.policy_version,
            "v1",
        )
        reg.close()

    def test_rejecting_v3_keeps_v2_active_and_only_stops_v3(self) -> None:
        reg = PolicyRegistry(":memory:")
        v1 = FeaturePolicy("f1", "v1", "mock", "gpt-4o", "p1")
        v2 = FeaturePolicy("f1", "v2", "mock", "gpt-4o-mini", "p1")
        v3 = FeaturePolicy("f1", "v3", "mock", "gpt-4o-mini", "p1")
        reg.register_policy(v1, activate=True)
        reg.register_policy(v2)
        reg.register_policy(v3)

        # Promote v2 (previous_approved becomes v1)
        reg.start_canary(CanaryConfig("f1", "v1", "v2", 50.0, canary_run_id="run_v2"))
        reg.promote_canary("f1", expected_run_id="run_v2")
        self.assertEqual(reg.get_active_policy("f1").policy_version, "v2")
        self.assertEqual(reg.get_previous_approved_version("f1"), "v1")

        # Test v3 against v2, then reject v3
        reg.start_canary(CanaryConfig("f1", "v2", "v3", 50.0, canary_run_id="run_v3"))
        reg.reject_canary("f1", expected_run_id="run_v3")

        # v2 MUST remain active; only the v3 canary stops
        self.assertEqual(reg.get_active_policy("f1").policy_version, "v2")
        self.assertIsNone(reg.get_active_canary("f1"))
        reg.close()


class BatchDeadlineAndMaturityTests(unittest.TestCase):
    def test_batch_deadline_completion_rate_checks_due_ts_50_pct(self) -> None:
        store = TraceStore(":memory:")
        due = 2000.0
        # Record 1 finishes before due_ts (on time); Record 2 finishes after due_ts (late)
        for tid, end_ts in [("rec_on_time", 1950.0), ("rec_late", 5600.0)]:
            store.upsert_task(
                TaskRecord(
                    task_id=tid,
                    feature_id="batch_job",
                    tenant_scope="t1",
                    policy_version="v1",
                    experiment_arm="candidate",
                    start_ts=1900.0,
                    end_ts=end_ts,
                    duration_ms=(end_ts - 1900.0) * 1000.0,
                    status=TaskStatus.OK,
                    cache_disposition=CacheDisposition.DISABLED,
                    due_ts=due,
                )
            )
        metrics = DiagnosticsEngine(store).cohort_metrics(
            feature_id="batch_job",
            policy_version="v1",
            experiment_arm="candidate",
        )
        self.assertEqual(metrics.completed_tasks, 2)
        self.assertAlmostEqual(metrics.deadline_completion_rate, 0.5, places=6)
        store.close()

    def test_outcome_definition_as_of_ts_and_open_conversation_maturity(self) -> None:
        store = TraceStore(":memory:")
        # Conversation 1: turn 1 at t=1000, follow-up turn 2 at t=1900 (open/recent at as_of=2000 with 48h window)
        # Task 1 also has an immediate schema_valid outcome at t=1001, and a future human_confirmed outcome at t=2500.
        store.upsert_task(
            TaskRecord(
                task_id="c1_t1",
                feature_id="chat",
                tenant_scope="t1",
                policy_version="v1",
                experiment_arm="control",
                start_ts=1000.0,
                end_ts=1001.0,
                duration_ms=100.0,
                status=TaskStatus.OK,
                cache_disposition=CacheDisposition.DISABLED,
                conversation_id="conv_open",
            )
        )
        store.upsert_task(
            TaskRecord(
                task_id="c1_t2",
                feature_id="chat",
                tenant_scope="t1",
                policy_version="v1",
                experiment_arm="control",
                start_ts=1900.0,
                end_ts=1901.0,
                duration_ms=100.0,
                status=TaskStatus.OK,
                cache_disposition=CacheDisposition.DISABLED,
                conversation_id="conv_open",
            )
        )
        # Mature task c2_t1 at t=1000 with schema_valid at 1001 and human_confirmed at 2500
        store.upsert_task(
            TaskRecord(
                task_id="c2_t1",
                feature_id="chat",
                tenant_scope="t1",
                policy_version="v1",
                experiment_arm="control",
                start_ts=1000.0,
                end_ts=1001.0,
                duration_ms=100.0,
                status=TaskStatus.OK,
                cache_disposition=CacheDisposition.DISABLED,
                conversation_id="conv_closed",
            )
        )
        store.record_outcome(
            OutcomeRecord("o_schema", "c2_t1", "schema_valid", "v1", "validator", True, observed_at=1001.0)
        )
        store.record_outcome(
            OutcomeRecord("o_human_future", "c2_t1", "human_confirmed", "v1", "reviewer", False, observed_at=2500.0)
        )

        # Historical report at as_of_ts=2000 with 500s maturity window, graded on human_confirmed:
        # - conv_open has latest turn at 1900 (age 100s < 500s) -> excluded as immature_pending!
        # - conv_closed is mature (age 1000s >= 500s), but schema_valid is ignored and human_confirmed at 2500 is in the future!
        m_hist = DiagnosticsEngine(store).cohort_metrics(
            feature_id="chat",
            policy_version="v1",
            experiment_arm="control",
            outcome_definition="human_confirmed",
            maturity_window_seconds=500.0,
            as_of_ts=2000.0,
            aggregation_unit="conversation",
        )
        self.assertEqual(m_hist.immature_pending_tasks, 1)  # conv_open stays unresolved/pending
        self.assertEqual(m_hist.task_count, 1)  # only conv_closed is mature
        self.assertEqual(m_hist.labeled_outcomes, 0)  # neither schema_valid nor future human label leaked

        # Later report at as_of_ts=2600 sees the human_confirmed=False label
        m_later = DiagnosticsEngine(store).cohort_metrics(
            feature_id="chat",
            policy_version="v1",
            experiment_arm="control",
            outcome_definition="human_confirmed",
            maturity_window_seconds=500.0,
            as_of_ts=2600.0,
            aggregation_unit="conversation",
        )
        self.assertEqual(m_later.labeled_outcomes, 1)
        self.assertEqual(m_later.successful_tasks, 0)
        store.close()

    def test_unconfigured_missing_cost_upper_bound_returns_hold_inconclusive(self) -> None:
        # $1.00 control vs $0.72 candidate across 90 tasks, 10 missing bills, max_observed=$0.01.
        # With missing_cost_upper_bound_usd=None, MUST hold inconclusive rather than guessing $0.01!
        dist = DistributionStats(100, 150.0, 200.0, 220.0)
        base_kwargs = dict(
            feature_id="f1",
            completed_tasks=100,
            error_tasks=0,
            labeled_outcomes=100,
            pending_outcomes=0,
            successful_tasks=100,
            outcome_coverage=1.0,
            success_rate=1.0,
            avg_attempts_per_task=1.0,
            retry_spend_usd=0.0,
            retry_spend_fraction=0.0,
            exact_cache_hits=0,
            exact_cache_hit_rate=0.0,
            cached_input_fraction=0.0,
            total_task_ms=dist,
            critical_path_ms=dist,
            ttfa_ms=dist,
            server_ttfc_ms=dist,
            pre_call_ms=dist,
            visible_gen_tok_per_s=dist,
            stage_median_ms={},
            quality_by_input_class={},
            median_input_tokens=200.0,
            rate_limit_or_retry_attempts=0,
        )
        ctrl = CohortMetrics(
            policy_version="v1",
            experiment_arm="control",
            task_count=100,
            cost_complete_tasks=100,
            cost_coverage=1.0,
            total_cost_usd=1.00,
            cost_per_successful_task_usd=0.01,
            missing_cost_tasks=0,
            max_observed_task_cost_usd=0.01,
            **base_kwargs,
        )
        cand = CohortMetrics(
            policy_version="v2",
            experiment_arm="candidate",
            task_count=100,
            cost_complete_tasks=90,
            cost_coverage=0.90,
            total_cost_usd=0.72,
            cost_per_successful_task_usd=0.0072,
            missing_cost_tasks=10,
            max_observed_task_cost_usd=0.01,
            **base_kwargs,
        )
        criteria = CanaryAcceptanceCriteria(
            min_savings_pct=0.15,
            min_cost_coverage=0.90,
            max_quality_loss=0.05,
            missing_cost_upper_bound_usd=None,
        )
        decision = evaluate_canary(ctrl, cand, criteria)
        self.assertEqual(decision.verdict, CanaryVerdict.HOLD_INCONCLUSIVE)


class FallbackReservationAndRaceTests(unittest.TestCase):
    def test_unpriced_primary_timeout_still_records_known_fallback_spend(self) -> None:
        store = TraceStore(":memory:")
        recorder = AsyncTraceRecorder(store)
        adapter = MockProviderAdapter()
        # Primary times out with NO usage (partial_usage=None -> total_cost becomes None),
        # then fallback succeeds with known cost.
        adapter.inject_faults(
            [
                ProviderError("timeout", error_type="timeout", retryable=True, partial_usage=None),
                None,
            ]
        )
        guardrails = ExecutionGuardrails(feature_fallback_spend_ceiling_usd={"f1": 1.0})
        pol = FeaturePolicy(
            "f1",
            "v1",
            "mock",
            "gpt-4o",
            "p1",
            retry_budget=0,
            fallback_rules=(FallbackRule("mock", "gpt-4o-mini"),),
        )
        wrapper = FeatureWrapper(
            policy_selector=PolicySelector(None, {"f1": pol}),
            prompt_builder=_pb(),
            adapters={"mock": adapter},
            recorder=recorder,
            guardrails=guardrails,
        )
        res = wrapper.execute(feature_id="f1", tenant_scope="t1", feature_input={"text": "hello world"})
        self.assertEqual(res.status, TaskStatus.OK)
        self.assertIsNone(res.total_cost_usd)  # cumulative task cost is unknown due to primary timeout
        # Fallback ledger MUST still have increased by the fallback's known charge!
        self.assertGreater(guardrails.get_fallback_spend("f1"), 0.0)
        recorder.close()
        store.close()

    def test_concurrent_requests_racing_for_last_fallback_budget_cannot_overspend(self) -> None:
        class SlowFallbackAdapter(MockProviderAdapter):
            def invoke(self, request: AdapterRequest, *, timeout_s: float):
                if request.model == "gpt-4o":
                    raise ProviderError("503", error_type="server_error", retryable=True)
                time.sleep(0.03)  # hold fallback open so concurrent thread races
                return super().invoke(request, timeout_s=timeout_s)

        store = TraceStore(":memory:")
        recorder = AsyncTraceRecorder(store)
        adapter = SlowFallbackAdapter()
        # Estimate for gpt-4o-mini with max_output_tokens=64 is ~0.00004 USD; ceiling allows ONLY 1 reservation
        guardrails = ExecutionGuardrails(
            feature_fallback_spend_ceiling_usd={"f1": 0.00005},
            feature_outage_behavior={"f1": OutageBehavior.RECOVERABLE_ERROR},
        )
        pol = FeaturePolicy(
            "f1",
            "v1",
            "mock",
            "gpt-4o",
            "p1",
            max_output_tokens=64,
            retry_budget=0,
            fallback_rules=(FallbackRule("mock", "gpt-4o-mini"),),
        )
        wrapper = FeatureWrapper(
            policy_selector=PolicySelector(None, {"f1": pol}),
            prompt_builder=_pb(),
            adapters={"mock": adapter},
            recorder=recorder,
            guardrails=guardrails,
        )

        barrier = threading.Barrier(2)
        outcomes: list[str] = []
        lock = threading.Lock()

        def _worker(i: int) -> None:
            barrier.wait()
            try:
                wrapper.execute(feature_id="f1", tenant_scope="t1", feature_input={"text": f"race {i}"})
                with lock:
                    outcomes.append("ok")
            except ProviderError as exc:
                with lock:
                    outcomes.append(exc.error_type)

        t1 = threading.Thread(target=_worker, args=(1,))
        t2 = threading.Thread(target=_worker, args=(2,))
        t1.start()
        t2.start()
        t1.join(timeout=2.0)
        t2.join(timeout=2.0)

        self.assertEqual(outcomes.count("ok"), 1)
        self.assertEqual(outcomes.count("fallback_budget_exhausted"), 1)
        recorder.close()
        store.close()


class MigrationAndNarrowerIssuesTests(unittest.TestCase):
    def test_sqlite_migration_opens_legacy_trace_and_registry_databases(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            trace_path = Path(tmp) / "legacy_traces.db"
            reg_path = Path(tmp) / "legacy_registry.db"

            # Create legacy TraceStore DB (without canary_run_id or due_ts columns)
            conn = sqlite3.connect(str(trace_path))
            conn.executescript(
                """
                CREATE TABLE tasks (
                    task_id TEXT PRIMARY KEY,
                    feature_id TEXT NOT NULL,
                    tenant_scope TEXT NOT NULL,
                    policy_version TEXT NOT NULL,
                    experiment_arm TEXT NOT NULL,
                    start_ts REAL NOT NULL,
                    end_ts REAL,
                    duration_ms REAL,
                    status TEXT NOT NULL,
                    cache_disposition TEXT NOT NULL,
                    conversation_id TEXT,
                    input_class TEXT
                );
                INSERT INTO tasks VALUES (
                    'old_task_1', 'f1', 't1', 'v1', 'baseline',
                    1000.0, 1000.2, 200.0, 'ok', 'disabled', NULL, NULL
                );
                """
            )
            conn.commit()
            conn.close()

            # Create legacy PolicyRegistry DB (canaries keyed by feature_id)
            rconn = sqlite3.connect(str(reg_path))
            rconn.executescript(
                """
                CREATE TABLE policies (
                    feature_id TEXT NOT NULL,
                    policy_version TEXT NOT NULL,
                    policy_json TEXT NOT NULL,
                    PRIMARY KEY (feature_id, policy_version)
                );
                CREATE TABLE feature_state (
                    feature_id TEXT PRIMARY KEY,
                    active_policy_version TEXT NOT NULL,
                    previous_approved_version TEXT
                );
                CREATE TABLE canaries (
                    feature_id TEXT PRIMARY KEY,
                    control_policy_version TEXT NOT NULL,
                    candidate_policy_version TEXT NOT NULL,
                    candidate_traffic_pct REAL NOT NULL,
                    criteria_json TEXT NOT NULL,
                    active INTEGER NOT NULL
                );
                """
            )
            p_json = json.dumps(
                {
                    "feature_id": "f1",
                    "policy_version": "v1",
                    "provider": "mock",
                    "model": "gpt-4o",
                    "prompt_version": "p1",
                }
            )
            rconn.execute("INSERT INTO policies VALUES ('f1', 'v1', ?)", (p_json,))
            rconn.execute("INSERT INTO feature_state VALUES ('f1', 'v1', NULL)")
            rconn.execute(
                "INSERT INTO canaries VALUES ('f1', 'v1', 'v1', 10.0, ?, 0)",
                (
                    json.dumps(
                        {
                            "max_quality_loss": 0.02,
                            "p95_latency_budget_ms": 1000.0,
                            "min_savings_pct": 0.15,
                            "min_samples_per_arm": 30,
                            "min_outcome_coverage": 0.8,
                            "min_cost_coverage": 0.9,
                        }
                    ),
                ),
            )
            rconn.commit()
            rconn.close()

            # Opening both with current code must migrate cleanly and preserve old data
            store = TraceStore(trace_path)
            tasks = store.get_tasks(feature_id="f1")
            self.assertEqual(len(tasks), 1)
            self.assertEqual(tasks[0].task_id, "old_task_1")
            self.assertIsNone(tasks[0].canary_run_id)
            store.close()

            reg = PolicyRegistry(reg_path)
            self.assertEqual(reg.get_active_policy("f1").policy_version, "v1")
            reg.register_policy(FeaturePolicy("f1", "v2", "mock", "gpt-4o-mini", "p1"))
            reg.start_canary(CanaryConfig("f1", "v1", "v2", 50.0, canary_run_id="run_after_migration"))
            self.assertEqual(reg.get_active_canary("f1").canary_run_id, "run_after_migration")
            reg.close()

    def test_task_level_assignment_uses_task_id_even_when_conversation_id_supplied(self) -> None:
        reg = PolicyRegistry(":memory:")
        v1 = FeaturePolicy("f1", "v1", "mock", "gpt-4o", "p1")
        v2 = FeaturePolicy("f1", "v2", "mock", "gpt-4o-mini", "p1")
        reg.register_policy(v1, activate=True)
        reg.register_policy(v2)
        reg.start_canary(
            CanaryConfig(
                "f1",
                "v1",
                "v2",
                50.0,
                canary_run_id="run_task_level",
                assignment_unit="task",
            )
        )
        selector = PolicySelector(reg, {"f1": v1})
        # Same conversation_id across 20 different task_ids must produce BOTH arms (randomized by task_id)
        arms = {
            selector.select("f1", task_id=f"task_{i}", conversation_id="same_conv").experiment_arm
            for i in range(20)
        }
        self.assertEqual(arms, {"control", "candidate"})
        reg.close()

    def test_stream_propagates_idempotency_key_onto_yielded_tool_event(self) -> None:
        class ToolAdapter(MockProviderAdapter):
            def stream(self, request: AdapterRequest, *, timeout_s: float):
                yield StreamEvent(kind="tool_event", tool_event={"name": "create_ticket"})
                yield StreamEvent(kind="done", finish_reason="stop")

        store = TraceStore(":memory:")
        recorder = AsyncTraceRecorder(store)
        pol = FeaturePolicy("f1", "v1", "mock", "gpt-4o", "p1")
        wrapper = FeatureWrapper(
            policy_selector=PolicySelector(None, {"f1": pol}),
            prompt_builder=_pb(),
            adapters={"mock": ToolAdapter()},
            recorder=recorder,
        )
        events = list(
            wrapper.stream(
                feature_id="f1",
                tenant_scope="t1",
                feature_input={"text": "create"},
                idempotency_key="idem_key_99",
            )
        )
        tool_events = [e for e in events if e.kind == "tool_event"]
        self.assertEqual(len(tool_events), 1)
        self.assertEqual(tool_events[0].tool_event.get("idempotency_key"), "idem_key_99")
        recorder.close()
        store.close()


if __name__ == "__main__":
    unittest.main()

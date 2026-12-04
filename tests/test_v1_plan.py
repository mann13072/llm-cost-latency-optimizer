"""Deterministic V1 release-plan tests covering all three verdicts, reproducibility,
billing reconciliation, protected classes, and scoped promotion (plan.md).
"""

from __future__ import annotations

import json
import time
import unittest

from llm_optimizer.adapters.mock import MockProviderAdapter
from llm_optimizer.models import (
    CachePermissions,
    CanaryVerdict,
    CriticalClassConstraint,
    FeaturePolicy,
)
from llm_optimizer.pilot import (
    build_ticket_prompt_builder,
    evaluate_ticket_output,
    generate_ticket_dataset,
)
from llm_optimizer.registry import PolicyRegistry
from llm_optimizer.store import TraceStore
from llm_optimizer.v1 import TicketClassifierV1Workflow, default_v1_ticket_criteria


def _perfect_classifier(req) -> str:
    user_text = next((m.content.lower() for m in reversed(req.messages) if m.role == "user"), "")
    if any(w in user_text for w in ("invoice", "vat", "refund", "charged", "proration", "payment")):
        return json.dumps({"queue": "billing"})
    if any(w in user_text for w in ("webhook", "sdk", "ssl", "429", "latency", "502", "api")):
        return json.dumps({"queue": "technical"})
    if any(w in user_text for w in ("mfa", "saml", "sso", "owner", "audit", "role", "locked")):
        return json.dumps({"queue": "account"})
    return json.dumps({"queue": "shipping"})


class V1PlanWorkflowTests(unittest.TestCase):
    def _build_workflow(self, response_fn=_perfect_classifier):
        reg = PolicyRegistry(":memory:")
        store = TraceStore(":memory:")
        adapter = MockProviderAdapter(response_fn=response_fn, simulate_timing_without_sleep=True)
        base = FeaturePolicy(
            feature_id="ticket_classifier",
            policy_version="v1_baseline",
            provider="mock",
            model="gpt-4o",
            prompt_version="ticket_v1_dynamic_prefix",
            max_output_tokens=64,
        )
        cand = FeaturePolicy(
            feature_id="ticket_classifier",
            policy_version="v2_mini_cached",
            provider="mock",
            model="gpt-4o-mini",
            prompt_version="ticket_v2_stable_prefix",
            cache_permissions=CachePermissions(native_prefix_cache=True),
            max_output_tokens=64,
        )
        wf = TicketClassifierV1Workflow(
            feature_id="ticket_classifier",
            registry=reg,
            store=store,
            prompt_builder=build_ticket_prompt_builder(),
            adapters={"mock": adapter},
            default_policy=base,
        )
        return wf, reg, store, adapter, base, cand

    def test_v1_scoped_workflow_reproducible_cutoff_and_explicit_apply(self) -> None:
        wf, reg, store, _adapter, base, cand = self._build_workflow()
        cfg = wf.register_comparison(
            run_id="v1_run_billing_subset",
            baseline_policy=base,
            candidate_policy=cand,
            eligible_signals={"segment": "routine_billing"},
            candidate_traffic_pct=50.0,
            criteria=default_v1_ticket_criteria(),
            start_immediately=True,
        )

        # Send 320 eligible routine_billing tickets + 10 excluded shipping tickets
        dataset = generate_ticket_dataset(320, prefix="elig")
        for ex in dataset:
            res = wf.classify_ticket(
                ticket_id=ex.example_id,
                tenant_scope=ex.tenant_scope,
                ticket_input=ex.feature_input,
                request_signals={"segment": "routine_billing"},
                input_class=ex.input_class,
            )
            wf.ingest_reviewer_label(
                ticket_id=res.task_id,
                is_correct=evaluate_ticket_output(res.output_text, ex.expected_label),
            )

        # Excluded tickets must stay on baseline and not enter the canary run
        excl_res = wf.classify_ticket(
            ticket_id="excl_ship_1",
            tenant_scope="t0",
            ticket_input={"ticket_id": "excl_ship_1", "tenant_scope": "t0", "text": "parcel delayed"},
            request_signals={"segment": "shipping"},
            input_class="shipping",
        )
        self.assertEqual(excl_res.policy_version, "v1_baseline")
        self.assertEqual(excl_res.experiment_arm, "baseline")

        wf.recorder.flush()
        cutoff_ts = time.time()

        # Review-only evaluation (default)
        report1 = wf.evaluate_run(cfg.canary_run_id, as_of_ts=cutoff_ts, data_source="simulated_mock")
        self.assertEqual(report1.verdict, CanaryVerdict.PROMOTE)
        self.assertFalse(report1.applied)
        self.assertEqual(report1.data_source, "simulated_mock")
        self.assertEqual(report1.eligible_signals, {"segment": "routine_billing"})
        self.assertIsNotNone(report1.quality_loss_upper_bound_pct_points)
        self.assertLessEqual(report1.quality_loss_upper_bound_pct_points, 2.0)

        # Verify reproducibility at recorded cutoff even after newer tickets arrive
        time.sleep(0.01)
        wf.classify_ticket(
            ticket_id="post_cutoff_1",
            tenant_scope="t0",
            ticket_input={"ticket_id": "post_cutoff_1", "tenant_scope": "t0", "text": "invoice #999"},
            request_signals={"segment": "routine_billing"},
            input_class="billing",
        )
        report2 = wf.evaluate_run(cfg.canary_run_id, as_of_ts=cutoff_ts, data_source="simulated_mock")
        self.assertEqual(report1.to_dict(), report2.to_dict())

        # Explicitly apply reviewed decision -> promotes ONLY routine_billing, leaves shipping on v1_baseline
        applied_report = wf.apply_decision(report1)
        self.assertTrue(applied_report.applied)
        self.assertEqual(reg.get_active_policy("ticket_classifier").policy_version, "v1_baseline")
        self.assertEqual(
            wf.selector.select(
                "ticket_classifier",
                task_id="after_1",
                request_signals={"segment": "routine_billing"},
            ).policy.policy_version,
            "v2_mini_cached",
        )
        self.assertEqual(
            wf.selector.select(
                "ticket_classifier",
                task_id="after_2",
                request_signals={"segment": "shipping"},
            ).policy.policy_version,
            "v1_baseline",
        )

        wf.close()
        store.close()
        reg.close()

    def test_v1_fixture_hold_on_missing_billing_then_reconcile_to_promote(self) -> None:
        wf, reg, store, adapter, base, cand = self._build_workflow()
        cfg = wf.register_comparison(
            run_id="v1_run_missing_bill",
            baseline_policy=base,
            candidate_policy=cand,
            candidate_traffic_pct=50.0,
            criteria=default_v1_ticket_criteria(missing_cost_upper_bound_usd=None),
            start_immediately=True,
        )

        dropped_ticket_id = None
        dataset = generate_ticket_dataset(320, prefix="mb")
        for idx, ex in enumerate(dataset):
            # Drop usage on one candidate ticket so cost_coverage stays >95% but missing_cost_tickets == 1
            if dropped_ticket_id is None and idx > 10:
                arm = wf.selector.select("ticket_classifier", task_id=ex.example_id).experiment_arm
                if arm == "candidate":
                    adapter.drop_usage_on_next_call()
                    dropped_ticket_id = ex.example_id

            res = wf.classify_ticket(
                ticket_id=ex.example_id,
                tenant_scope=ex.tenant_scope,
                ticket_input=ex.feature_input,
                input_class=ex.input_class,
            )
            wf.ingest_reviewer_label(
                ticket_id=res.task_id,
                is_correct=evaluate_ticket_output(res.output_text, ex.expected_label),
            )

        self.assertIsNotNone(dropped_ticket_id)
        hold_report = wf.evaluate_run(cfg.canary_run_id, data_source="simulated_mock")
        self.assertEqual(hold_report.verdict, CanaryVerdict.HOLD_INCONCLUSIVE)
        self.assertEqual(hold_report.candidate.missing_cost_tickets, 1)

        # Reconcile billing for the missing attempt -> re-evaluating now promotes
        spans = store.get_spans_for_task(dropped_ticket_id)
        att_id = next(s.attempt_id for s in spans if s.attempt_id is not None)
        wf.ingest_billing_reconciliation(
            attempt_id=att_id,
            task_id=dropped_ticket_id,
            provider="mock",
            model="gpt-4o-mini",
            raw_usage={
                "input_tokens_ordinary": 40,
                "input_tokens_cached_read": 340,
                "input_tokens_cache_write": 0,
                "output_tokens": 6,
            },
        )
        promoted_report = wf.evaluate_run(cfg.canary_run_id, data_source="simulated_mock")
        self.assertEqual(promoted_report.candidate.missing_cost_tickets, 0)
        self.assertEqual(promoted_report.verdict, CanaryVerdict.PROMOTE)

        wf.close()
        store.close()
        reg.close()

    def test_v1_fixture_reject_on_critical_class_failure_retains_control(self) -> None:
        # Candidate fails all 'shipping' tickets while succeeding on all others
        def _bad_on_shipping(req) -> str:
            out = _perfect_classifier(req)
            if req.model == "gpt-4o-mini" and '"shipping"' in out:
                return json.dumps({"queue": "technical"})
            return out

        wf, reg, store, _adapter, base, cand = self._build_workflow(response_fn=_bad_on_shipping)
        criteria = default_v1_ticket_criteria(
            protected_classes=(CriticalClassConstraint("shipping", max_quality_loss=0.01, min_samples_per_arm=20),)
        )
        cfg = wf.register_comparison(
            run_id="v1_run_critical_fail",
            baseline_policy=base,
            candidate_policy=cand,
            candidate_traffic_pct=50.0,
            criteria=criteria,
            start_immediately=True,
        )

        for ex in generate_ticket_dataset(200, prefix="crit"):
            res = wf.classify_ticket(
                ticket_id=ex.example_id,
                tenant_scope=ex.tenant_scope,
                ticket_input=ex.feature_input,
                input_class=ex.input_class,
            )
            wf.ingest_reviewer_label(
                ticket_id=res.task_id,
                is_correct=evaluate_ticket_output(res.output_text, ex.expected_label),
            )

        report = wf.evaluate_run(cfg.canary_run_id, data_source="simulated_mock")
        self.assertEqual(report.verdict, CanaryVerdict.REJECT_ROLLBACK)
        self.assertTrue(any("Critical class 'shipping'" in r for r in report.reasons))

        applied = wf.apply_decision(report)
        self.assertTrue(applied.applied)
        self.assertEqual(reg.get_active_policy("ticket_classifier").policy_version, "v1_baseline")
        self.assertIsNone(reg.get_active_canary("ticket_classifier"))

        wf.close()
        store.close()
        reg.close()

    def test_v1_fixture_hold_on_insufficient_quality_evidence(self) -> None:
        wf, reg, store, _adapter, base, cand = self._build_workflow()
        cfg = wf.register_comparison(
            run_id="v1_run_small_sample",
            baseline_policy=base,
            candidate_policy=cand,
            candidate_traffic_pct=50.0,
            criteria=default_v1_ticket_criteria(),
            start_immediately=True,
        )

        # 100 total tickets (~50 per arm, >= 40 floor) is still too small for <=2pp 95% upper bound
        for ex in generate_ticket_dataset(100, prefix="small"):
            res = wf.classify_ticket(
                ticket_id=ex.example_id,
                tenant_scope=ex.tenant_scope,
                ticket_input=ex.feature_input,
                input_class=ex.input_class,
            )
            wf.ingest_reviewer_label(
                ticket_id=res.task_id,
                is_correct=evaluate_ticket_output(res.output_text, ex.expected_label),
            )

        report = wf.evaluate_run(cfg.canary_run_id, data_source="simulated_mock")
        self.assertEqual(report.verdict, CanaryVerdict.HOLD_INCONCLUSIVE)
        self.assertGreater(report.quality_loss_upper_bound_pct_points, 2.0)

        # Applying HOLD_INCONCLUSIVE makes no policy change
        applied = wf.apply_decision(report)
        self.assertFalse(applied.applied)
        self.assertIsNotNone(reg.get_active_canary("ticket_classifier"))

        wf.close()
        store.close()
        reg.close()


if __name__ == "__main__":
    unittest.main()

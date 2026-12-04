"""Deterministic acceptance tests for the simulated release experiment runner."""

from __future__ import annotations

import unittest

from llm_optimizer.models import CanaryVerdict
from llm_optimizer.simulate import format_simulation_report, run_simulated_release


class SimulatedReleaseTests(unittest.TestCase):
    def test_cheaper_same_quality_promotes_and_defaults_to_review_only(self) -> None:
        res = run_simulated_release("cheaper-same-quality", seed=42)
        self.assertEqual(len(res.reports), 1)
        rep = res.reports[0].report
        self.assertEqual(rep.verdict, CanaryVerdict.PROMOTE)
        self.assertFalse(rep.applied)
        self.assertGreater(res.excluded_ticket_count, 0)
        self.assertEqual(res.active_policy_after, "v1_baseline_gpt4o")
        self.assertEqual(len(res.routing_rules_after), 0)

        # Explicit apply updates ONLY the eligible billing_form routing rule, leaving default v1
        applied_res = run_simulated_release("cheaper-same-quality", seed=42, apply_decision=True)
        self.assertTrue(applied_res.reports[0].report.applied)
        self.assertEqual(applied_res.active_policy_after, "v1_baseline_gpt4o")
        self.assertEqual(len(applied_res.routing_rules_after), 1)
        self.assertEqual(applied_res.routing_rules_after[0]["match_signals"], {"intake_category": "billing_form"})
        self.assertEqual(applied_res.routing_rules_after[0]["policy_version"], "v2_candidate_mini_cached")

    def test_late_billing_holds_at_first_cutoff_promotes_at_final_and_reproduces_first(self) -> None:
        res = run_simulated_release("late-billing", seed=42)
        self.assertEqual(len(res.reports), 2)
        first = res.reports[0].report
        final = res.reports[1].report

        self.assertEqual(first.verdict, CanaryVerdict.HOLD_INCONCLUSIVE)
        self.assertEqual(first.candidate.missing_cost_tickets, 8)

        self.assertEqual(final.candidate.missing_cost_tickets, 0)
        self.assertEqual(final.verdict, CanaryVerdict.PROMOTE)
        self.assertTrue(res.first_cutoff_reproduced_identically)

    def test_cheap_but_wrong_rejects_and_reports_protected_class_regressions(self) -> None:
        res = run_simulated_release("cheap-but-wrong", seed=42)
        bundle = res.reports[0]
        self.assertEqual(bundle.report.verdict, CanaryVerdict.REJECT_ROLLBACK)
        self.assertTrue(any("urgent_billing" in r for r in bundle.report.reasons))
        self.assertIn("urgent_billing", bundle.protected_class_results)
        self.assertGreater(len(bundle.regression_examples), 0)
        for ex in bundle.regression_examples:
            self.assertEqual(ex["baseline_predicted"], ex["expected_queue"])
            self.assertNotEqual(ex["candidate_predicted"], ex["expected_queue"])

        text = format_simulation_report(res)
        self.assertIn("1. What did we test?", text)
        self.assertIn("5. What should we do?", text)

    def test_same_seed_and_scenario_is_deterministic(self) -> None:
        r1 = run_simulated_release("late-billing", seed=99)
        r2 = run_simulated_release("late-billing", seed=99)
        self.assertEqual(r1.to_dict(), r2.to_dict())


if __name__ == "__main__":
    unittest.main()

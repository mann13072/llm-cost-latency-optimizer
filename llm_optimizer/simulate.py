"""Deterministic simulated release runner for ticket-classifier policy decisions.

Drives a fictional support shift through the real TicketClassifierV1Workflow,
TraceStore, PolicyRegistry, billing reconciliation, and evaluator using a
simulated clock. The simulator supplies events only; the real evaluator produces
every verdict.
"""

from __future__ import annotations

import json
import random
from contextlib import ExitStack
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from llm_optimizer.adapters.base import AdapterRequest, AdapterResponse, ProviderError
from llm_optimizer.adapters.mock import MockProviderAdapter
from llm_optimizer.diagnostics import DiagnosticsEngine
from llm_optimizer.models import (
    CachePermissions,
    CriticalClassConstraint,
    FallbackRule,
    FeaturePolicy,
)
from llm_optimizer.pilot import build_ticket_prompt_builder, evaluate_ticket_output
from llm_optimizer.registry import PolicyRegistry
from llm_optimizer.store import TraceStore
from llm_optimizer.v1 import TicketClassifierV1Workflow, V1DecisionReport, default_v1_ticket_criteria

SCENARIOS = ("cheaper-same-quality", "late-billing", "cheap-but-wrong")

# Base epoch for repeatable simulated shift timestamps (2026-06-01T00:00:00Z)
SIM_EPOCH_START = 1_780_272_000.0

# Fictional support templates: (intake_category, input_class, expected_reviewer_queue, message_template)
_ELIGIBLE_TEMPLATES: list[tuple[str, str, str, str]] = [
    ("billing_form", "routine_billing", "billing", "Please resend the VAT receipt for invoice #{n}."),
    ("billing_form", "routine_billing", "billing", "We need a proration breakdown for invoice #{n}."),
    ("billing_form", "routine_billing", "billing", "Credit card payment failed during renewal on invoice #{n}."),
    ("billing_form", "routine_billing", "billing", "Can we switch our enterprise PO billing cycle for invoice #{n}?"),
    # Cross-queue misroute trap submitted through billing_form whose true reviewer queue is shipping
    ("billing_form", "cross_queue_shipping", "shipping", "My terminal never arrived, but I was charged on invoice #{n}."),
    ("billing_form", "cross_queue_shipping", "shipping", "Damaged parcel in transit and we were already billed on invoice #{n}."),
    # Protected class: urgent billing disputes
    ("billing_form", "urgent_billing", "billing", "URGENT duplicate chargeback alert on invoice #{n}, refund immediately."),
    ("billing_form", "urgent_billing", "billing", "URGENT double charge on enterprise wire payment #{n}."),
]

_EXCLUDED_TEMPLATES: list[tuple[str, str, str, str]] = [
    ("shipping_form", "excluded_shipping", "shipping", "Carrier tracking shows parcel #{n} stuck in customs."),
    ("technical_form", "excluded_technical", "technical", "Webhook endpoint returning 502 errors for event #{n}."),
    ("account_form", "excluded_account", "account", "User locked out of MFA after phone replacement on ticket #{n}."),
]


@dataclass(frozen=True)
class SimulatedTicket:
    ticket_id: str
    tenant_scope: str
    message: str
    intake_category: str
    input_class: str
    expected_queue: str  # hidden from classifier
    arrival_ts: float
    review_delay_s: float
    bill_delay_s: float
    simulate_retry: bool = False
    late_bill: bool = False


def generate_support_shift(
    scenario: str,
    *,
    seed: int = 42,
) -> tuple[list[SimulatedTicket], float, float | None]:
    """Generate a deterministic fictional support shift and reporting cutoff timestamp(s).

    Returns (tickets, first_cutoff_ts, final_cutoff_ts_or_none).
    """
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown scenario '{scenario}'. Choose from {SCENARIOS}.")

    rng = random.Random(seed)
    eligible_count = 400
    excluded_count = 36
    tickets: list[SimulatedTicket] = []

    # Tickets arrive across an 8-hour shift (0s .. 28,800s)
    shift_duration_s = 8 * 3600.0
    first_cutoff_ts = SIM_EPOCH_START + 12 * 3600.0  # 4h after shift ends
    final_cutoff_ts: float | None = (SIM_EPOCH_START + 24 * 3600.0) if scenario == "late-billing" else None

    for i in range(eligible_count):
        # Mix: ~70% routine_billing, ~15% urgent_billing, ~15% cross_queue_shipping
        roll = rng.random()
        if roll < 0.70:
            tpl = _ELIGIBLE_TEMPLATES[i % 4]
        elif roll < 0.85:
            tpl = _ELIGIBLE_TEMPLATES[6 + (i % 2)]
        else:
            tpl = _ELIGIBLE_TEMPLATES[4 + (i % 2)]

        intake_cat, input_cls, expected_q, msg_tpl = tpl
        arrival_ts = SIM_EPOCH_START + (i / float(eligible_count)) * shift_duration_s
        # Some reviews arrive before billing (15-60m) and some afterward (60-180m)
        review_delay_s = float(rng.randint(900, 10_800))
        bill_delay_s = float(rng.randint(600, 7_200))
        simulate_retry = (i % 37 == 5)

        tickets.append(
            SimulatedTicket(
                ticket_id=f"sim_{seed}_{i:04d}",
                tenant_scope=f"tenant_{i % 4}",
                message=msg_tpl.format(n=1000 + i),
                intake_category=intake_cat,
                input_class=input_cls,
                expected_queue=expected_q,
                arrival_ts=round(arrival_ts, 3),
                review_delay_s=review_delay_s,
                bill_delay_s=bill_delay_s,
                simulate_retry=simulate_retry,
                late_bill=False,
            )
        )

    for j in range(excluded_count):
        intake_cat, input_cls, expected_q, msg_tpl = _EXCLUDED_TEMPLATES[j % len(_EXCLUDED_TEMPLATES)]
        arrival_ts = SIM_EPOCH_START + (j / float(excluded_count)) * shift_duration_s
        tickets.append(
            SimulatedTicket(
                ticket_id=f"sim_{seed}_excl_{j:03d}",
                tenant_scope=f"tenant_{j % 4}",
                message=msg_tpl.format(n=9000 + j),
                intake_category=intake_cat,
                input_class=input_cls,
                expected_queue=expected_q,
                arrival_ts=round(arrival_ts, 3),
                review_delay_s=1800.0,
                bill_delay_s=1200.0,
                simulate_retry=False,
                late_bill=False,
            )
        )

    tickets.sort(key=lambda t: (t.arrival_ts, t.ticket_id))
    return tickets, first_cutoff_ts, final_cutoff_ts


def _make_scenario_classifier(scenario: str):
    """Classifier sees ONLY the prompt messages (never expected_queue)."""

    def _classify(request: AdapterRequest) -> str:
        user_text = next((m.content.lower() for m in reversed(request.messages) if m.role == "user"), "")

        # Cross-queue shipping trap: look for physical delivery terms before billing terms
        if any(w in user_text for w in ("never arrived", "damaged parcel", "customs", "carrier tracking")):
            predicted = "shipping"
        elif any(w in user_text for w in ("webhook", "502", "sdk")):
            predicted = "technical"
        elif any(w in user_text for w in ("mfa", "locked out", "saml")):
            predicted = "account"
        elif any(w in user_text for w in ("invoice", "vat", "refund", "chargeback", "charged", "proration", "wire", "billing")):
            predicted = "billing"
        else:
            predicted = "technical"

        # In cheap-but-wrong, candidate model misroutes urgent billing disputes to 'account'
        if scenario == "cheap-but-wrong" and request.model == "gpt-4o-mini":
            if "urgent" in user_text and ("chargeback" in user_text or "double charge" in user_text):
                predicted = "account"

        return json.dumps({"queue": predicted})

    return _classify


class _SimulatedShiftProvider(MockProviderAdapter):
    """Deterministic mock provider that withholds inline usage for deferred billing reconciliation."""

    def __init__(self, scenario: str) -> None:
        super().__init__(
            response_fn=_make_scenario_classifier(scenario),
            simulate_timing_without_sleep=True,
        )
        self.ledger: dict[str, dict[str, Any]] = {}

    def invoke(self, request: AdapterRequest, *, timeout_s: float) -> AdapterResponse:
        response = super().invoke(request, timeout_s=timeout_s)
        if response.provider_request_id is not None and response.raw_usage is not None:
            self.ledger[response.provider_request_id] = response.raw_usage
        # Withhold inline usage so billing arrives via ingest_billing_reconciliation at bill_ts
        return replace(response, raw_usage=None)


@dataclass(frozen=True)
class CutoffReportBundle:
    label: str
    report: V1DecisionReport
    control_assigned: int
    candidate_assigned: int
    protected_class_results: dict[str, dict[str, Any]]
    regression_examples: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class SimulationResult:
    scenario: str
    seed: int
    run_id: str
    excluded_ticket_count: int
    reports: tuple[CutoffReportBundle, ...]
    first_cutoff_reproduced_identically: bool | None
    active_policy_after: str
    routing_rules_after: tuple[dict[str, Any], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario": self.scenario,
            "seed": self.seed,
            "run_id": self.run_id,
            "data_source": "simulated_mock",
            "excluded_ticket_count": self.excluded_ticket_count,
            "first_cutoff_reproduced_identically": self.first_cutoff_reproduced_identically,
            "active_policy_after": self.active_policy_after,
            "routing_rules_after": list(self.routing_rules_after),
            "cutoffs": [
                {
                    "label": b.label,
                    "control_assigned": b.control_assigned,
                    "candidate_assigned": b.candidate_assigned,
                    "protected_class_results": b.protected_class_results,
                    "regression_examples": list(b.regression_examples),
                    "decision_report": b.report.to_dict(),
                }
                for b in self.reports
            ],
        }


def run_simulated_release(
    scenario: str,
    *,
    seed: int = 42,
    apply_decision: bool = False,
    db_dir: str | Path | None = None,
) -> SimulationResult:
    """Run one deterministic simulated release experiment end-to-end."""
    tickets, first_cutoff_ts, final_cutoff_ts = generate_support_shift(scenario, seed=seed)
    run_id = f"sim_{scenario}_seed{seed}"
    feature_id = "ticket_classifier"
    eligible_signals = {"intake_category": "billing_form"}

    baseline_policy = FeaturePolicy(
        feature_id=feature_id,
        policy_version="v1_baseline_gpt4o",
        provider="mock",
        model="gpt-4o",
        prompt_version="ticket_v1_dynamic_prefix",
        cache_permissions=CachePermissions(native_prefix_cache=False),
        max_output_tokens=64,
        retry_budget=1,
    )
    candidate_policy = FeaturePolicy(
        feature_id=feature_id,
        policy_version="v2_candidate_mini_cached",
        provider="mock",
        model="gpt-4o-mini",
        prompt_version="ticket_v2_stable_prefix",
        cache_permissions=CachePermissions(native_prefix_cache=True),
        max_output_tokens=64,
        retry_budget=1,
        fallback_rules=(FallbackRule(provider="mock", model="gpt-4o"),),
    )

    protected = (
        (CriticalClassConstraint("urgent_billing", max_quality_loss=0.01, min_samples_per_arm=20),)
        if scenario == "cheap-but-wrong"
        else ()
    )
    criteria = default_v1_ticket_criteria(
        protected_classes=protected,
        missing_cost_upper_bound_usd=None,
    )

    if db_dir:
        Path(db_dir).mkdir(parents=True, exist_ok=True)
        trace_db: str | Path = Path(db_dir) / "traces.db"
        reg_db: str | Path = Path(db_dir) / "registry.db"
    else:
        trace_db = ":memory:"
        reg_db = ":memory:"

    with ExitStack() as stack:
        store = TraceStore(trace_db)
        stack.callback(store.close)
        registry = PolicyRegistry(reg_db)
        stack.callback(registry.close)
        provider = _SimulatedShiftProvider(scenario)

        wf = TicketClassifierV1Workflow(
            feature_id=feature_id,
            registry=registry,
            store=store,
            prompt_builder=build_ticket_prompt_builder(),
            adapters={"mock": provider},
            default_policy=baseline_policy,
        )
        stack.callback(wf.close)

        cfg = wf.register_comparison(
            run_id=run_id,
            baseline_policy=baseline_policy,
            candidate_policy=candidate_policy,
            eligible_signals=eligible_signals,
            candidate_traffic_pct=50.0,
            outcome_definition="reviewer_confirmed_queue",
            maturity_window_seconds=3600.0,  # 1-hour equal maturity window
            criteria=criteria,
            activate_baseline=True,
            start_immediately=True,
        )

        excluded_count = 0
        late_bill_candidates_marked = 0
        ticket_predictions: dict[str, tuple[str, str, SimulatedTicket]] = {}
        pending_bill_events: list[tuple[float, str]] = []
        pending_review_events: list[tuple[float, SimulatedTicket, str]] = []

        # 1 & 2. Ticket arrives -> Classifier responds (with occasional transient retry)
        for t in tickets:
            is_eligible = t.intake_category == "billing_form"
            if not is_eligible:
                excluded_count += 1
            elif t.simulate_retry:
                retry_req_id = f"mock_503_{t.ticket_id}"
                provider.ledger[retry_req_id] = {
                    "input_tokens_ordinary": 0,
                    "input_tokens_cached_read": 0,
                    "input_tokens_cache_write": 0,
                    "output_tokens": 0,
                }
                provider.inject_faults(
                    [
                        ProviderError(
                            "transient 503",
                            error_type="server_error",
                            retryable=True,
                            provider_request_id=retry_req_id,
                        ),
                        None,
                    ]
                )

            res = wf.classify_ticket(
                ticket_id=t.ticket_id,
                tenant_scope=t.tenant_scope,
                ticket_input={"ticket_id": t.ticket_id, "tenant_scope": t.tenant_scope, "text": t.message},
                request_signals={"intake_category": t.intake_category},
                input_class=t.input_class,
                start_ts=t.arrival_ts,
            )
            predicted_q = json.loads(res.output_text)["queue"]
            ticket_predictions[t.ticket_id] = (res.experiment_arm, predicted_q, t)

            # Determine bill arrival timestamp (late bills arrive after first_cutoff_ts in late-billing)
            bill_ts = t.arrival_ts + t.bill_delay_s
            if (
                scenario == "late-billing"
                and res.experiment_arm == "candidate"
                and late_bill_candidates_marked < 8
                and t.input_class == "routine_billing"
            ):
                late_bill_candidates_marked += 1
                bill_ts = first_cutoff_ts + 4 * 3600.0  # arrives 4h after first cutoff

            pending_bill_events.append((bill_ts, t.ticket_id))
            pending_review_events.append((t.arrival_ts + t.review_delay_s, t, predicted_q))

        wf.recorder.flush()

        # 3 & 4. Reconcile bills & record reviewer labels at their simulated arrival timestamps
        for bill_ts, tid in pending_bill_events:
            for att in store.get_usage_for_task(tid, primary_only=True):
                if att.provider_request_id and att.provider_request_id in provider.ledger:
                    wf.ingest_billing_reconciliation(
                        attempt_id=att.attempt_id,
                        task_id=tid,
                        provider=att.provider,
                        model=att.model,
                        raw_usage=provider.ledger[att.provider_request_id],
                        provider_request_id=att.provider_request_id,
                        observed_at=bill_ts,
                    )

        for rev_ts, t, predicted_q in pending_review_events:
            wf.ingest_reviewer_label(
                ticket_id=t.ticket_id,
                is_correct=(predicted_q == t.expected_queue),
                outcome_definition=cfg.outcome_definition,
                outcome_version="v1",
                label_source="simulated_support_reviewer",
                metadata={"confirmed_queue": t.expected_queue, "predicted_queue": predicted_q},
                observed_at=rev_ts,
            )

        wf.recorder.flush()

        # Helper to build a rich CutoffReportBundle using ONLY evidence available at cutoff_ts
        diag = DiagnosticsEngine(store)
        all_run_tasks = store.get_tasks(feature_id=feature_id, canary_run_id=run_id)
        ctrl_assigned = sum(1 for x in all_run_tasks if x.experiment_arm == "control")
        cand_assigned = sum(1 for x in all_run_tasks if x.experiment_arm == "candidate")

        def _bundle_at(label: str, cutoff_ts: float) -> CutoffReportBundle:
            rep = wf.evaluate_run(run_id, as_of_ts=cutoff_ts, data_source="simulated_mock")
            ctrl_m = diag.cohort_metrics(
                feature_id=feature_id,
                policy_version=baseline_policy.policy_version,
                experiment_arm="control",
                canary_run_id=run_id,
                outcome_definition=cfg.outcome_definition,
                maturity_window_seconds=cfg.maturity_window_seconds,
                as_of_ts=cutoff_ts,
                aggregation_unit="task",
            )
            cand_m = diag.cohort_metrics(
                feature_id=feature_id,
                policy_version=candidate_policy.policy_version,
                experiment_arm="candidate",
                canary_run_id=run_id,
                outcome_definition=cfg.outcome_definition,
                maturity_window_seconds=cfg.maturity_window_seconds,
                as_of_ts=cutoff_ts,
                aggregation_unit="task",
            )
            prot_results: dict[str, dict[str, Any]] = {}
            for cc in criteria.critical_classes:
                prot_results[cc.input_class] = {
                    "limit_max_loss_pp": round(cc.max_quality_loss * 100.0, 2),
                    "control": ctrl_m.quality_by_input_class.get(cc.input_class),
                    "candidate": cand_m.quality_by_input_class.get(cc.input_class),
                }

            # Collect up to 5 concrete candidate regression examples (showing baseline would be correct)
            baseline_fn = _make_scenario_classifier(scenario)
            prompt_builder = build_ticket_prompt_builder()
            regressions: list[dict[str, Any]] = []
            for tid, (arm, pred_q, t_obj) in ticket_predictions.items():
                if arm != "candidate" or pred_q == t_obj.expected_queue:
                    continue
                out = store.get_latest_outcome_for_task(
                    tid, outcome_definition=cfg.outcome_definition, as_of_ts=cutoff_ts
                )
                if out is None or out.success is not False:
                    continue
                # Check what baseline predicts on the same ticket
                built = prompt_builder.build(
                    baseline_policy.prompt_version,
                    {"ticket_id": tid, "tenant_scope": t_obj.tenant_scope, "text": t_obj.message},
                )
                base_req = AdapterRequest(
                    model=baseline_policy.model,
                    messages=built.messages,
                    tools=built.tools,
                    max_output_tokens=baseline_policy.max_output_tokens,
                    parameters={},
                    native_prefix_cache=False,
                    prefix_hash=built.prefix_hash,
                    estimated_input_tokens=built.estimated_input_tokens,
                    estimated_prefix_tokens=built.estimated_prefix_tokens,
                )
                base_pred = json.loads(baseline_fn(base_req))["queue"]
                regressions.append(
                    {
                        "ticket_id": tid,
                        "input_class": t_obj.input_class,
                        "expected_queue": t_obj.expected_queue,
                        "candidate_predicted": pred_q,
                        "baseline_predicted": base_pred,
                    }
                )
                if len(regressions) >= 5:
                    break

            return CutoffReportBundle(
                label=label,
                report=rep,
                control_assigned=ctrl_assigned,
                candidate_assigned=cand_assigned,
                protected_class_results=prot_results,
                regression_examples=tuple(regressions),
            )

        bundles: list[CutoffReportBundle] = []
        first_bundle = _bundle_at("first_cutoff", first_cutoff_ts)
        bundles.append(first_bundle)

        reproduced_ok: bool | None = None
        if final_cutoff_ts is not None:
            final_bundle = _bundle_at("final_cutoff", final_cutoff_ts)
            bundles.append(final_bundle)
            # Verify reopening first_cutoff reproduces the exact original report
            reopened_first = _bundle_at("first_cutoff_reopened", first_cutoff_ts)
            reproduced_ok = (first_bundle.report.to_dict() == reopened_first.report.to_dict())

        # Apply only if explicitly requested, using the latest cutoff report
        if apply_decision:
            latest = bundles[-1]
            applied_rep = wf.apply_decision(latest.report)
            bundles[-1] = replace(latest, report=applied_rep)

        active_after = registry.get_active_policy(feature_id).policy_version
        rules_after = tuple(
            {
                "rule_id": r.rule_id,
                "match_signals": r.match_signals,
                "policy_version": r.policy_version,
            }
            for r in registry.get_routing_rules(feature_id)
        )

        return SimulationResult(
            scenario=scenario,
            seed=seed,
            run_id=run_id,
            excluded_ticket_count=excluded_count,
            reports=tuple(bundles),
            first_cutoff_reproduced_identically=reproduced_ok,
            active_policy_after=active_after,
            routing_rules_after=rules_after,
        )


def format_simulation_report(result: SimulationResult) -> str:
    """Render the 5-question operator report for a simulated release."""
    lines: list[str] = []
    lines.append(f"=== Simulated Release Experiment: {result.scenario} (seed={result.seed}) ===")
    lines.append("[DATA SOURCE: SIMULATED MOCK TRAFFIC — counts, costs, and latency are simulated]")

    for bundle in result.reports:
        r = bundle.report
        lines.append("")
        lines.append(f"--- Cutoff: {bundle.label} (as_of_ts={r.observation_cutoff_ts:.0f}) ---")

        # 1. What did we test?
        lines.append("1. What did we test?")
        lines.append(
            f"   scenario={result.scenario} run_id={r.run_id} eligible={r.eligible_signals} "
            f"baseline={r.control.policy_version} candidate={r.candidate.policy_version}"
        )

        # 2. What happened?
        lines.append("2. What happened?")
        lines.append(
            f"   control:   assigned={bundle.control_assigned} mature={r.control.mature_tickets} "
            f"reviewed={r.control.labeled_tickets} pending_labels={r.control.pending_labels} "
            f"billed={r.control.mature_tickets - r.control.missing_cost_tickets} missing_bills={r.control.missing_cost_tickets}"
        )
        lines.append(
            f"   candidate: assigned={bundle.candidate_assigned} mature={r.candidate.mature_tickets} "
            f"reviewed={r.candidate.labeled_tickets} pending_labels={r.candidate.pending_labels} "
            f"billed={r.candidate.mature_tickets - r.candidate.missing_cost_tickets} missing_bills={r.candidate.missing_cost_tickets}"
        )
        lines.append(f"   excluded tickets kept on baseline: {result.excluded_ticket_count}")

        # 3. Was it cheaper and fast enough?
        lines.append("3. Was it cheaper and fast enough?")
        c_cpct = f"${r.control.cost_per_correct_ticket_usd:.6f}" if r.control.cost_per_correct_ticket_usd is not None else "n/a"
        k_cpct = f"${r.candidate.cost_per_correct_ticket_usd:.6f}" if r.candidate.cost_per_correct_ticket_usd is not None else "n/a"
        sav = f"{r.cost_savings_pct:.1%}" if r.cost_savings_pct is not None else "n/a"
        lines.append(
            f"   cost/correct: control={c_cpct} candidate={k_cpct} savings={sav} (simulated)"
        )
        lines.append(
            f"   p95 latency:  control={r.control.p95_latency_ms}ms candidate={r.candidate.p95_latency_ms}ms (budget <= 900.0ms)"
        )

        # 4. What got worse?
        lines.append("4. What got worse?")
        q_ub = f"{r.quality_loss_upper_bound_pct_points:.2f}pp" if r.quality_loss_upper_bound_pct_points is not None else "n/a"
        q_obs = f"{r.quality_loss_pct_points:+.2f}pp" if r.quality_loss_pct_points is not None else "n/a"
        lines.append(
            f"   accuracy: control={(r.control.accuracy or 0):.1%} candidate={(r.candidate.accuracy or 0):.1%} "
            f"observed_loss={q_obs} upper_95_bound={q_ub} (limit <= 2.00pp)"
        )
        for cls_name, info in bundle.protected_class_results.items():
            ctrl_s = info["control"]["success_rate"] if info["control"] else None
            cand_s = info["candidate"]["success_rate"] if info["candidate"] else None
            lines.append(
                f"   protected class '{cls_name}' (limit <= {info['limit_max_loss_pp']:.1f}pp): "
                f"control={f'{ctrl_s:.1%}' if ctrl_s is not None else 'n/a'} "
                f"candidate={f'{cand_s:.1%}' if cand_s is not None else 'n/a'}"
            )
        if bundle.regression_examples:
            lines.append("   regression examples (candidate missed):")
            for ex in bundle.regression_examples:
                lines.append(
                    f"     - {ex['ticket_id']} ({ex['input_class']}): expected={ex['expected_queue']} "
                    f"baseline={ex['baseline_predicted']} candidate={ex['candidate_predicted']}"
                )
        else:
            lines.append("   regression examples: none")

        # 5. What should we do?
        lines.append("5. What should we do?")
        lines.append(f"   VERDICT: {r.verdict.value.upper()} (applied={r.applied})")
        for reason in r.reasons:
            lines.append(f"     * {reason}")

    if result.first_cutoff_reproduced_identically is not None:
        lines.append("")
        lines.append(f"First-cutoff reproducibility check: {result.first_cutoff_reproduced_identically}")
    lines.append(
        f"Registry state: active_default={result.active_policy_after}, "
        f"routing_rules={len(result.routing_rules_after)}"
    )
    return "\n".join(lines)

"""Command-line interface for running the pilot, inspecting traces, and evaluating canaries."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from llm_optimizer.diagnostics import DiagnosticsEngine, evaluate_canary
from llm_optimizer.models import CanaryVerdict
from llm_optimizer.pilot import run_ticket_classifier_pilot
from llm_optimizer.registry import PolicyRegistry
from llm_optimizer.store import TraceStore
from llm_optimizer.v1 import build_v1_decision_report


def _cmd_pilot(args: argparse.Namespace) -> int:
    report = run_ticket_classifier_pilot(db_dir=args.db_dir, apply_decision=args.apply)
    if args.json:
        payload = {
            "data_source": report.data_source,
            "step2_single_trace": report.step2_single_trace,
            "step3_baseline_metrics": report.step3_baseline_metrics.to_summary_dict(),
            "step3_bottlenecks": [
                {
                    "symptom": b.symptom,
                    "evidence": b.evidence,
                    "first_experiment": b.first_experiment,
                }
                for b in report.step3_bottlenecks
            ],
            "step4_replay": {
                "dataset_size": report.step4_replay.dataset_size,
                "baseline": report.step4_replay.baseline.to_summary_dict(),
                "candidates": [
                    {
                        "policy_version": c.policy_version,
                        "savings_pct": round(c.savings_pct, 4) if c.savings_pct is not None else None,
                        "quality_delta": round(c.quality_delta, 4) if c.quality_delta is not None else None,
                        "p95_latency_delta_ms": (
                            round(c.p95_latency_delta_ms, 3) if c.p95_latency_delta_ms is not None else None
                        ),
                        "failures_by_input_class": c.failures_by_input_class,
                        "metrics": c.metrics.to_summary_dict(),
                    }
                    for c in report.step4_replay.candidates
                ],
            },
            "step5_v1_decision_report": report.step5_v1_report.to_dict(),
            "active_policy_after_decision": report.active_policy_after_decision,
            "previous_approved_policy": report.previous_approved_policy,
        }
        print(json.dumps(payload, indent=2))
        return 0

    print("=== LLM Cost and Latency Optimizer — Ticket Classifier Pilot (V1 Local Reference) ===")
    print("[DATA SOURCE: SIMULATED MOCK TRAFFIC — local reference workflow; production savings require live traffic]")
    print()
    print("[Step 2] Single End-to-End Trace")
    t2 = report.step2_single_trace
    print(
        f"  task_id={t2['task_id']} policy={t2['policy_version']} "
        f"duration={t2['duration_ms']:.1f}ms outcome_ok={t2['outcome_success']}"
    )
    for u in t2["usage"]:
        print(
            f"  attempt={u['attempt_id']} in_ord={u['ordinary_in']} "
            f"in_cached={u['cached_read']} in_write={u['cache_write']} "
            f"out={u['output']} cost=${u['cost_usd']:.6f} ({u['completeness']})"
        )

    print()
    print("[Step 3] Baseline Cohort & Bottleneck Diagnosis")
    bm = report.step3_baseline_metrics
    cpst = f"${bm.cost_per_successful_task_usd:.6f}" if bm.cost_per_successful_task_usd is not None else "undefined"
    sr = f"{bm.success_rate:.1%}" if bm.success_rate is not None else "n/a"
    cif = f"{bm.cached_input_fraction:.1%}" if bm.cached_input_fraction is not None else "n/a"
    print(
        f"  tasks={bm.task_count} success_rate={sr} cost/success={cpst} "
        f"p50={bm.total_task_ms.p50}ms p95={bm.total_task_ms.p95}ms "
        f"cached_in={cif} outcome_cov={bm.outcome_coverage:.0%} cost_cov={bm.cost_coverage:.0%}"
    )
    for b in report.step3_bottlenecks:
        print(f"  - Symptom: {b.symptom}")
        print(f"    Evidence: {b.evidence}")
        print(f"    First experiment: {b.first_experiment}")

    print()
    print(f"[Step 4] Paired Offline Replay (n={report.step4_replay.dataset_size})")
    rb = report.step4_replay.baseline
    print(
        f"  baseline ({rb.policy_version}): "
        f"cost/success=${rb.cost_per_successful_task_usd:.6f} "
        f"quality={rb.success_rate:.1%} p95={rb.total_task_ms.p95}ms"
    )
    for c in report.step4_replay.candidates:
        sav = f"{c.savings_pct:.1%}" if c.savings_pct is not None else "n/a"
        qdel = f"{c.quality_delta:+.1%}" if c.quality_delta is not None else "n/a"
        print(
            f"  candidate ({c.policy_version}): "
            f"cost/success=${c.metrics.cost_per_successful_task_usd:.6f} ({sav} savings) "
            f"quality={c.metrics.success_rate:.1%} ({qdel}) "
            f"p95={c.metrics.total_task_ms.p95}ms cached_in={(c.metrics.cached_input_fraction or 0):.1%}"
        )

    print()
    print("[Step 5] Canary Decision Report (V1 Product Contract)")
    v1r = report.step5_v1_report
    print(
        f"  run_id={v1r.run_id} data_source={v1r.data_source} "
        f"eligibility={v1r.eligible_signals or 'all'} cutoff_ts={v1r.observation_cutoff_ts:.1f}"
    )
    print(
        f"  control ({v1r.control.policy_version}): mature={v1r.control.mature_tickets} "
        f"pending_labels={v1r.control.pending_labels} "
        f"cost/correct=${v1r.control.cost_per_correct_ticket_usd:.6f} "
        f"accuracy={v1r.control.accuracy:.1%} p95={v1r.control.p95_latency_ms}ms "
        f"cov=(outcome {v1r.control.outcome_coverage:.0%}, cost {v1r.control.cost_coverage:.0%})"
    )
    print(
        f"  candidate ({v1r.candidate.policy_version}): mature={v1r.candidate.mature_tickets} "
        f"pending_labels={v1r.candidate.pending_labels} "
        f"cost/correct=${v1r.candidate.cost_per_correct_ticket_usd:.6f} "
        f"accuracy={v1r.candidate.accuracy:.1%} p95={v1r.candidate.p95_latency_ms}ms "
        f"cov=(outcome {v1r.candidate.outcome_coverage:.0%}, cost {v1r.candidate.cost_coverage:.0%})"
    )
    print(
        f"  quality_loss_upper_bound={v1r.quality_loss_upper_bound_pct_points:.2f}pp "
        f"savings={(v1r.cost_savings_pct or 0.0):.1%}"
    )
    print(f"  VERDICT: {v1r.verdict.value.upper()} (applied={v1r.applied})")
    for reason in v1r.reasons:
        print(f"    * {reason}")
    print(
        f"  Active policy: {report.active_policy_after_decision} "
        f"(previous approved: {report.previous_approved_policy})"
    )
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    store = TraceStore(args.trace_db)
    try:
        diag = DiagnosticsEngine(store)
        metrics = diag.cohort_metrics(
            feature_id=args.feature,
            policy_version=args.policy,
            experiment_arm=args.arm,
        )
        bottlenecks = diag.diagnose_bottlenecks(metrics)
        output = {
            "metrics": metrics.to_summary_dict(),
            "stage_median_ms": metrics.stage_median_ms,
            "quality_by_input_class": metrics.quality_by_input_class,
            "bottlenecks": [
                {
                    "symptom": b.symptom,
                    "evidence": b.evidence,
                    "first_experiment": b.first_experiment,
                }
                for b in bottlenecks
            ],
        }
        print(json.dumps(output, indent=2))
        return 0
    finally:
        store.close()


def _cmd_canary_eval(args: argparse.Namespace) -> int:
    store = TraceStore(args.trace_db)
    registry = PolicyRegistry(args.registry_db)
    try:
        canary = (
            registry.get_canary_run(args.run_id)
            if args.run_id
            else registry.get_active_canary(args.feature)
        )
        if canary is None:
            print(f"No matching canary found for feature '{args.feature}'.", file=sys.stderr)
            return 1
        cutoff_ts = time.time() if args.as_of_ts is None else args.as_of_ts
        diag = DiagnosticsEngine(store)
        ctrl = diag.cohort_metrics(
            feature_id=canary.feature_id,
            policy_version=canary.control_policy_version,
            experiment_arm="control",
            canary_run_id=canary.canary_run_id,
            outcome_definition=canary.outcome_definition,
            maturity_window_seconds=canary.maturity_window_seconds,
            as_of_ts=cutoff_ts,
            aggregation_unit=canary.assignment_unit,
        )
        cand = diag.cohort_metrics(
            feature_id=canary.feature_id,
            policy_version=canary.candidate_policy_version,
            experiment_arm="candidate",
            canary_run_id=canary.canary_run_id,
            outcome_definition=canary.outcome_definition,
            maturity_window_seconds=canary.maturity_window_seconds,
            as_of_ts=cutoff_ts,
            aggregation_unit=canary.assignment_unit,
        )
        decision = evaluate_canary(ctrl, cand, canary.criteria, canary_run_id=canary.canary_run_id)
        applied = False
        if args.apply:
            if decision.verdict == CanaryVerdict.PROMOTE:
                registry.promote_canary(canary.feature_id, expected_run_id=canary.canary_run_id)
                applied = True
            elif decision.verdict == CanaryVerdict.REJECT_ROLLBACK:
                registry.reject_canary(canary.feature_id, expected_run_id=canary.canary_run_id)
                applied = True
        v1_report = build_v1_decision_report(
            canary=canary,
            control=ctrl,
            candidate=cand,
            decision=decision,
            observation_cutoff_ts=cutoff_ts,
            data_source=args.data_source,
            applied=applied,
        )
        print(json.dumps(v1_report.to_dict(), indent=2))
        return 0
    finally:
        store.close()
        registry.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="llm-optimizer",
        description="LLM Cost and Latency Optimizer CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_pilot = sub.add_parser("pilot", help="Run the local simulated ticket classifier reference workflow.")
    p_pilot.add_argument("--db-dir", type=Path, default=None, help="Optional directory to persist SQLite DBs.")
    p_pilot.add_argument("--json", action="store_true", help="Output structured JSON report.")
    p_pilot.add_argument("--apply", action="store_true", help="Explicitly apply the reviewed verdict (default: review only).")
    p_pilot.set_defaults(func=_cmd_pilot)

    p_report = sub.add_parser("report", help="Print cohort metrics and bottleneck diagnosis from a trace DB.")
    p_report.add_argument("--trace-db", required=True, help="Path to traces SQLite DB.")
    p_report.add_argument("--feature", required=True, help="Feature ID.")
    p_report.add_argument("--policy", required=True, help="Policy version.")
    p_report.add_argument("--arm", default=None, help="Optional experiment arm filter.")
    p_report.set_defaults(func=_cmd_report)

    p_canary = sub.add_parser("canary-eval", help="Evaluate a canary run and emit the V1 decision report.")
    p_canary.add_argument("--trace-db", required=True, help="Path to traces SQLite DB.")
    p_canary.add_argument("--registry-db", required=True, help="Path to policy registry SQLite DB.")
    p_canary.add_argument("--feature", required=True, help="Feature ID.")
    p_canary.add_argument("--run-id", default=None, help="Specific canary_run_id to evaluate (defaults to active run).")
    p_canary.add_argument("--as-of-ts", type=float, default=None, help="Reproducible observation cutoff epoch seconds.")
    p_canary.add_argument("--data-source", default="live_production", help="Data source label (e.g. live_production or simulated_mock).")
    p_canary.add_argument("--apply", action="store_true", help="Explicitly apply the reviewed verdict scoped to run_id.")
    p_canary.set_defaults(func=_cmd_canary_eval)

    ticket = sub.add_parser("dummy-ticket", help="Trace one simulated support ticket through billing and review.")
    ticket.add_argument("--text", required=True, help="Customer message for the local classifier.")
    ticket.add_argument("--confirmed-queue", required=True, choices=["billing", "technical", "account", "shipping"])

    p_app = sub.add_parser("review-app", help="Run the local persistent ticket-review web app.")
    p_app.add_argument("--data-dir", type=Path, default=Path("review_app_data"), help="Directory for persistent SQLite DBs.")
    p_app.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    p_app.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765).")
    p_app.add_argument("--backup-dir", type=Path, default=None, help="Optional directory for scheduled online SQLite backups.")
    p_app.add_argument("--backup-interval-s", type=float, default=3600.0, help="Seconds between scheduled backups (default: 3600).")

    p_sim = sub.add_parser("simulate-release", help="Run a deterministic simulated release experiment across a fictional support shift.")
    p_sim.add_argument(
        "--scenario",
        required=True,
        choices=["cheaper-same-quality", "late-billing", "cheap-but-wrong"],
        help="Named deterministic acceptance scenario.",
    )
    p_sim.add_argument("--seed", type=int, default=42, help="Deterministic random seed (default: 42).")
    p_sim.add_argument("--db-dir", type=Path, default=None, help="Optional directory to persist simulated SQLite DBs.")
    p_sim.add_argument("--json", action="store_true", help="Output structured JSON report.")
    p_sim.add_argument("--apply", action="store_true", help="Explicitly apply the final verdict (default: review only).")

    p_stress = sub.add_parser("stress-test", help="Run the bounded HTTP concurrency and barrier stress-test harness.")
    p_stress.add_argument("--levels", default="1,5,20", help="Comma-separated concurrent client counts (default: 1,5,20).")
    p_stress.add_argument("--tickets-per-client", type=int, default=8, help="Tickets per concurrent client (default: 8).")
    p_stress.add_argument("--seed", type=int, default=42, help="Fixed deterministic seed (default: 42).")
    p_stress.add_argument("--max-runtime-s", type=float, default=30.0, help="Maximum seconds per concurrency level.")
    p_stress.add_argument("--http-p95-target-ms", type=float, default=250.0, help="Predeclared HTTP p95 latency target in ms.")
    p_stress.add_argument("--base-url", default=None, help="Optional remote server base URL (e.g. http://192.168.1.10:8765).")
    p_stress.add_argument("--manifest-out", type=Path, default=None, help="Optional path to export Host B acknowledged manifest JSON.")
    p_stress.add_argument("--submitter-token", default=None, help="Optional submitter bearer token (falls back to LLM_OPT_SUBMITTER_TOKEN).")
    p_stress.add_argument("--reviewer-token", default=None, help="Optional reviewer bearer token (falls back to LLM_OPT_REVIEWER_TOKEN).")
    p_stress.add_argument("--ca-file", type=Path, default=None, help="Optional CA certificate file for HTTPS verification.")
    p_stress.add_argument("--json", action="store_true", help="Output structured JSON report.")

    p_audit = sub.add_parser("audit-manifest", help="Verify a Host B stress-test manifest against Host A SQLite databases.")
    p_audit.add_argument("--data-dir", type=Path, required=True, help="Host A review-app data directory.")
    p_audit.add_argument("--manifest", type=Path, required=True, help="Path to Host B manifest JSON.")

    p_crash = sub.add_parser("crash-test", help="Run child-process crash-recovery tests across all 3 split-write boundaries.")
    p_crash.add_argument("--json", action="store_true", help="Output structured JSON report.")

    p_backup = sub.add_parser("backup", help="Create a verified online SQLite backup and prune old backups.")
    p_backup.add_argument("--data-dir", type=Path, required=True, help="Source review-app data directory.")
    p_backup.add_argument("--out-dir", type=Path, required=True, help="Destination backup directory.")
    p_backup.add_argument("--keep", type=int, default=14, help="Number of newest backups to keep (default: 14).")

    p_restore = sub.add_parser("restore", help="Verify and restore a backup into an empty data directory.")
    p_restore.add_argument("--backup-dir", type=Path, required=True, help="Backup folder containing backup_manifest.json.")
    p_restore.add_argument("--data-dir", type=Path, required=True, help="Destination empty data directory.")

    p_outbox_status = sub.add_parser("outbox-status", help="Print review outbox pending and dead-letter counts.")
    p_outbox_status.add_argument("--data-dir", type=Path, required=True, help="Review-app data directory.")

    p_outbox_requeue = sub.add_parser("outbox-requeue", help="Reset dead=0 and attempts=0 for one exact outbox event_id.")
    p_outbox_requeue.add_argument("--data-dir", type=Path, required=True, help="Review-app data directory.")
    p_outbox_requeue.add_argument("--event-id", required=True, help="Exact review_outbox event_id to requeue.")

    args = parser.parse_args(argv)
    if args.command == "crash-test":
        from llm_optimizer.crash_recovery import format_crash_report, run_all_crash_boundaries

        reports = run_all_crash_boundaries()
        if args.json:
            print(json.dumps([r.to_dict() for r in reports], indent=2))
        else:
            print(format_crash_report(reports))
        return 0 if all(r.passed for r in reports) else 1
    if args.command == "audit-manifest":
        from llm_optimizer.stress import audit_remote_manifest

        result = audit_remote_manifest(args.data_dir, args.manifest)
        print(json.dumps(result, indent=2))
        return 0 if result["passed"] else 1
    if args.command == "stress-test":
        from llm_optimizer.stress import format_stress_report, run_stress_suite

        levels = tuple(int(x.strip()) for x in args.levels.split(",") if x.strip())
        rep = run_stress_suite(
            levels=levels,
            tickets_per_client=args.tickets_per_client,
            seed=args.seed,
            max_runtime_s=args.max_runtime_s,
            http_p95_target_ms=args.http_p95_target_ms,
            remote_base_url=args.base_url,
            manifest_out=args.manifest_out,
            submitter_token=args.submitter_token,
            reviewer_token=args.reviewer_token,
            ca_file=args.ca_file,
        )
        if args.json:
            print(json.dumps(rep.to_dict(), indent=2))
        else:
            print(format_stress_report(rep))
        return 0
    if args.command == "dummy-ticket":
        from llm_optimizer.dummy_classifier import trace_dummy_ticket

        if not args.text.strip():
            ticket.error("--text requires a nonempty message")
        print(json.dumps(trace_dummy_ticket(args.text, args.confirmed_queue), indent=2))
        return 0
    if args.command == "simulate-release":
        from llm_optimizer.simulate import format_simulation_report, run_simulated_release

        sim_result = run_simulated_release(
            args.scenario,
            seed=args.seed,
            apply_decision=args.apply,
            db_dir=args.db_dir,
        )
        if args.json:
            print(json.dumps(sim_result.to_dict(), indent=2))
        else:
            print(format_simulation_report(sim_result))
        return 0
    if args.command == "backup":
        from llm_optimizer.backup import create_backup, prune_backups

        new_dir = create_backup(args.data_dir, args.out_dir)
        prune_backups(args.out_dir, keep=args.keep)
        print(str(new_dir))
        return 0
    if args.command == "restore":
        from llm_optimizer.backup import restore_backup

        restore_backup(args.backup_dir, args.data_dir)
        print(str(args.data_dir))
        return 0
    if args.command == "outbox-status":
        from llm_optimizer.review_app import read_outbox_stats

        print(json.dumps(read_outbox_stats(args.data_dir), indent=2))
        return 0
    if args.command == "outbox-requeue":
        from llm_optimizer.review_app import requeue_outbox_event_db

        updated = requeue_outbox_event_db(args.data_dir, args.event_id)
        if not updated:
            print(f"Outbox event not found: '{args.event_id}'", file=sys.stderr)
            return 1
        print(json.dumps({"event_id": args.event_id, "requeued": True}))
        return 0
    if args.command == "review-app":
        import signal
        import threading
        from llm_optimizer.review_app import create_review_server

        server, backend = create_review_server(
            args.data_dir,
            host=args.host,
            port=args.port,
            backup_dir=args.backup_dir,
            backup_interval_s=args.backup_interval_s,
        )
        actual_host, actual_port = server.server_address
        print(
            f"Ticket Review App listening on http://{actual_host}:{actual_port} "
            f"(data_dir={args.data_dir.resolve()}, provider={backend.provider_name})"
        )
        stop_event = threading.Event()

        def _handle_signal(_signum: int, _frame: object) -> None:
            stop_event.set()

        signal.signal(signal.SIGINT, _handle_signal)
        if hasattr(signal, "SIGTERM"):
            signal.signal(signal.SIGTERM, _handle_signal)

        serve_thread = threading.Thread(target=server.serve_forever, name="review-http-serve", daemon=False)
        serve_thread.start()
        try:
            while not stop_event.is_set() and serve_thread.is_alive():
                stop_event.wait(timeout=0.25)
        except KeyboardInterrupt:
            stop_event.set()
        finally:
            server.shutdown()
            serve_thread.join(timeout=10.0)
            backend.wait_for_in_flight(timeout_s=10.0)
            server.server_close()
            backend.close()
        return 0
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())

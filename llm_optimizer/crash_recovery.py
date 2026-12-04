"""Child-process crash-recovery harness for all three split-write boundaries (Package 3).

Spawns the real review-app HTTP server in a child OS process with test-only hard-crash
points (os._exit(99)), restarts against the same SQLite directory, recovers through normal
HTTP entry points, and independently audits support_app.db and traces.db.
"""

from __future__ import annotations

import json
import os
import socket
import sqlite3
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _http_call(
    method: str,
    url: str,
    payload: dict[str, Any] | None = None,
    *,
    timeout_s: float = 5.0,
) -> tuple[int, dict[str, Any], str | None]:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with opener.open(req, timeout=timeout_s) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8")), None
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            body = json.loads(raw)
        except Exception:
            body = {"raw": raw}
        return exc.code, body, None
    except Exception as exc:
        return 0, {}, str(exc)


def _start_child_server(
    data_dir: Path,
    *,
    crash_point: str | None = None,
) -> tuple[subprocess.Popen, int]:
    port = _free_port()
    env = dict(os.environ)
    env.pop("LLM_OPT_CRASH_POINT", None)
    if crash_point is not None:
        env["LLM_OPT_CRASH_POINT"] = crash_point

    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "llm_optimizer",
            "review-app",
            "--data-dir",
            str(data_dir),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )
    # Wait for HTTP readiness
    deadline = time.perf_counter() + 10.0
    base = f"http://127.0.0.1:{port}"
    while time.perf_counter() < deadline:
        if proc.poll() is not None:
            out, err = proc.communicate(timeout=2.0)
            raise RuntimeError(
                f"Child server exited prematurely (code={proc.returncode}): {err.decode('utf-8', errors='replace')}"
            )
        st, _, err = _http_call("GET", f"{base}/api/tickets", timeout_s=1.0)
        if err is None and st == 200:
            return proc, port
        time.sleep(0.05)
    proc.terminate()
    raise TimeoutError("Child server did not become ready within 10s.")


def _stop_child(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=2.0)


def snapshot_databases(data_dir: Path) -> dict[str, Any]:
    """Independently inspect support_app.db and traces.db, counting every entity separately."""
    app_conn = sqlite3.connect(str(data_dir / "support_app.db"))
    app_conn.row_factory = sqlite3.Row
    trace_conn = sqlite3.connect(str(data_dir / "traces.db"))
    trace_conn.row_factory = sqlite3.Row
    try:
        subs = app_conn.execute("SELECT submission_id, ticket_id, status FROM submission_journal").fetchall()
        tickets = app_conn.execute(
            "SELECT ticket_id, submission_id, predicted_queue, confirmed_queue, review_version FROM support_tickets"
        ).fetchall()
        bills = app_conn.execute(
            "SELECT provider_request_id, ticket_id, reconciled FROM simulated_billing_ledger"
        ).fetchall()
        outbox = app_conn.execute(
            "SELECT event_id, ticket_id, delivered FROM review_outbox"
        ).fetchall()

        opt_tasks = trace_conn.execute("SELECT task_id, status FROM tasks").fetchall()
        opt_usage = trace_conn.execute(
            "SELECT attempt_id, task_id, cost_usd, usage_completeness, is_primary_billing FROM usage"
        ).fetchall()
        opt_outcomes = trace_conn.execute(
            "SELECT event_id, task_id, success FROM outcomes"
        ).fetchall()

        primary_usage = [u for u in opt_usage if u["is_primary_billing"] == 1]
        complete_primary = [
            u for u in primary_usage if u["usage_completeness"] == "complete" and u["cost_usd"] is not None
        ]
        return {
            "submissions": len(subs),
            "submission_statuses": [r["status"] for r in subs],
            "provider_dispatches": len(bills),
            "provider_bills": len(bills),
            "provider_bills_reconciled": sum(1 for b in bills if b["reconciled"] == 1),
            "tickets": len(tickets),
            "ticket_states": [
                {
                    "ticket_id": t["ticket_id"],
                    "predicted": t["predicted_queue"],
                    "confirmed": t["confirmed_queue"],
                    "review_version": t["review_version"],
                }
                for t in tickets
            ],
            "review_outbox_total": len(outbox),
            "review_outbox_pending": sum(1 for o in outbox if o["delivered"] == 0),
            "optimizer_tasks": len(opt_tasks),
            "optimizer_usage_primary": len(primary_usage),
            "optimizer_usage_complete": len(complete_primary),
            "optimizer_outcomes": len(opt_outcomes),
        }
    finally:
        app_conn.close()
        trace_conn.close()


@dataclass(frozen=True)
class CrashBoundaryReport:
    boundary: str
    crash_exit_code: int | None
    state_before_termination: str
    state_after_crash_before_recovery: dict[str, Any]
    recovery_action: str
    final_audit: dict[str, Any]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "boundary": self.boundary,
            "crash_exit_code": self.crash_exit_code,
            "state_before_termination": self.state_before_termination,
            "state_after_crash_before_recovery": self.state_after_crash_before_recovery,
            "recovery_action": self.recovery_action,
            "final_audit": self.final_audit,
            "passed": self.passed,
        }


def run_boundary_1(root_dir: Path) -> CrashBoundaryReport:
    """Boundary 1: crash after provider durably records bill, before support_tickets saves receipt."""
    d = root_dir / "boundary_1"
    proc, port = _start_child_server(d, crash_point="after_provider_bill_before_ticket_save")
    base = f"http://127.0.0.1:{port}"
    try:
        st, _body, _err = _http_call(
            "POST",
            f"{base}/api/tickets",
            {"text": "Charged twice on invoice #5001", "submission_id": "crash_b1_sub_1"},
        )
        exit_code = proc.wait(timeout=5.0)
    finally:
        _stop_child(proc)

    after_crash = snapshot_databases(d)

    # Restart clean server and retry with original submission_id, then reconcile bill
    proc2, port2 = _start_child_server(d)
    base2 = f"http://127.0.0.1:{port2}"
    try:
        st_retry, rec, err_retry = _http_call(
            "POST",
            f"{base2}/api/tickets",
            {"text": "Charged twice on invoice #5001", "submission_id": "crash_b1_sub_1"},
        )
        tid = rec.get("ticket_id")
        st_bill, rec_billed, err_bill = _http_call("POST", f"{base2}/api/tickets/{tid}/reconcile", {})
    finally:
        _stop_child(proc2)

    final_audit = snapshot_databases(d)
    passed = (
        exit_code == 99
        and after_crash["submissions"] == 1
        and after_crash["provider_bills"] == 1
        and after_crash["tickets"] == 0
        and err_retry is None
        and st_retry == 200
        and err_bill is None
        and st_bill == 200
        and rec_billed.get("billing_status") == "reconciled"
        and final_audit["submissions"] == 1
        and final_audit["provider_dispatches"] == 1
        and final_audit["provider_bills"] == 1
        and final_audit["provider_bills_reconciled"] == 1
        and final_audit["tickets"] == 1
        and final_audit["optimizer_tasks"] == 1
        and final_audit["optimizer_usage_primary"] == 1
        and final_audit["optimizer_usage_complete"] == 1
    )
    return CrashBoundaryReport(
        boundary="1_after_provider_bill_before_ticket_save",
        crash_exit_code=exit_code,
        state_before_termination=f"POST /api/tickets (sub=crash_b1_sub_1) triggered hard crash (client saw status={st})",
        state_after_crash_before_recovery=after_crash,
        recovery_action=f"Restarted server; retried original submission_id -> HTTP {st_retry} (ticket_id={tid}); reconciled -> HTTP {st_bill}",
        final_audit=final_audit,
        passed=passed,
    )


def run_boundary_2(root_dir: Path) -> CrashBoundaryReport:
    """Boundary 2: crash after support_tickets saves review correction, before traces.db receives outcome."""
    d = root_dir / "boundary_2"

    # Setup: submit one ticket cleanly
    p_init, port_init = _start_child_server(d)
    try:
        st_sub, created, _ = _http_call(
            "POST",
            f"http://127.0.0.1:{port_init}/api/tickets",
            {"text": "Charged twice on invoice #5002", "submission_id": "crash_b2_sub_1"},
        )
        tid = created["ticket_id"]
    finally:
        _stop_child(p_init)

    # Crash during review correction (billing -> shipping)
    p_crash, port_crash = _start_child_server(d, crash_point="after_review_commit_before_optimizer_outcome")
    try:
        st_rev, _, _ = _http_call(
            "POST",
            f"http://127.0.0.1:{port_crash}/api/tickets/{tid}/review",
            {"confirmed_queue": "shipping"},
        )
        exit_code = p_crash.wait(timeout=5.0)
    finally:
        _stop_child(p_crash)

    after_crash = snapshot_databases(d)

    # Restart clean server -> startup outbox drain delivers outcome to traces.db
    p_rec, port_rec = _start_child_server(d)
    try:
        st_get, receipt, err_get = _http_call("GET", f"http://127.0.0.1:{port_rec}/api/tickets/{tid}")
    finally:
        _stop_child(p_rec)

    final_audit = snapshot_databases(d)
    passed = (
        st_sub == 201
        and exit_code == 99
        and after_crash["tickets"] == 1
        and after_crash["review_outbox_pending"] == 1
        and after_crash["optimizer_outcomes"] == 0
        and err_get is None
        and st_get == 200
        and receipt["predicted_queue"] == "billing"
        and receipt["confirmed_queue"] == "shipping"
        and receipt["review_version"] == 1
        and receipt["matched"] is False
        and final_audit["review_outbox_pending"] == 0
        and final_audit["optimizer_outcomes"] == 1
        and final_audit["provider_bills"] == 1
    )
    return CrashBoundaryReport(
        boundary="2_after_review_commit_before_optimizer_outcome",
        crash_exit_code=exit_code,
        state_before_termination=f"POST /api/tickets/{tid}/review (billing->shipping) triggered hard crash (client saw status={st_rev})",
        state_after_crash_before_recovery=after_crash,
        recovery_action=f"Restarted server (outbox drained on startup); GET receipt -> HTTP {st_get} (pred={receipt.get('predicted_queue')}, conf={receipt.get('confirmed_queue')}, ver={receipt.get('review_version')})",
        final_audit=final_audit,
        passed=passed,
    )


def run_boundary_3(root_dir: Path) -> CrashBoundaryReport:
    """Boundary 3: crash after traces.db records reconciled charge, before ledger marks reconciled=1."""
    d = root_dir / "boundary_3"

    # Setup: submit one ticket cleanly
    p_init, port_init = _start_child_server(d)
    try:
        st_sub, created, _ = _http_call(
            "POST",
            f"http://127.0.0.1:{port_init}/api/tickets",
            {"text": "Charged twice on invoice #5003", "submission_id": "crash_b3_sub_1"},
        )
        tid = created["ticket_id"]
    finally:
        _stop_child(p_init)

    # Crash during reconciliation after optimizer write, before ledger mark
    p_crash, port_crash = _start_child_server(d, crash_point="after_optimizer_reconcile_before_ledger_mark")
    try:
        st_rec, _, _ = _http_call("POST", f"http://127.0.0.1:{port_crash}/api/tickets/{tid}/reconcile", {})
        exit_code = p_crash.wait(timeout=5.0)
    finally:
        _stop_child(p_crash)

    after_crash = snapshot_databases(d)

    # Restart 1: run reconciliation again -> converges to 1 charge and marks ledger reconciled=1
    p_r1, port_r1 = _start_child_server(d)
    try:
        st_r1, rec1, err_r1 = _http_call("POST", f"http://127.0.0.1:{port_r1}/api/tickets/{tid}/reconcile", {})
    finally:
        _stop_child(p_r1)

    # Restart 2: verify receipt and ledger still agree after a second restart
    p_r2, port_r2 = _start_child_server(d)
    try:
        st_r2, rec2, err_r2 = _http_call("GET", f"http://127.0.0.1:{port_r2}/api/tickets/{tid}")
    finally:
        _stop_child(p_r2)

    final_audit = snapshot_databases(d)
    passed = (
        st_sub == 201
        and exit_code == 99
        and after_crash["optimizer_usage_complete"] == 1
        and after_crash["provider_bills_reconciled"] == 0
        and err_r1 is None
        and st_r1 == 200
        and err_r2 is None
        and st_r2 == 200
        and rec1["simulated_total_cost_usd"] == rec2["simulated_total_cost_usd"]
        and len(rec2["attempts"]) == 1
        and final_audit["provider_bills"] == 1
        and final_audit["provider_bills_reconciled"] == 1
        and final_audit["optimizer_usage_primary"] == 1
        and final_audit["optimizer_usage_complete"] == 1
    )
    return CrashBoundaryReport(
        boundary="3_after_optimizer_reconcile_before_ledger_mark",
        crash_exit_code=exit_code,
        state_before_termination=f"POST /api/tickets/{tid}/reconcile triggered hard crash (client saw status={st_rec})",
        state_after_crash_before_recovery=after_crash,
        recovery_action=f"Restart 1 re-ran reconcile -> HTTP {st_r1}; Restart 2 GET receipt -> HTTP {st_r2} (cost=${rec2.get('simulated_total_cost_usd')})",
        final_audit=final_audit,
        passed=passed,
    )


def run_all_crash_boundaries() -> tuple[CrashBoundaryReport, ...]:
    with tempfile.TemporaryDirectory(prefix="llm_opt_crash_") as tmp:
        root = Path(tmp)
        return (
            run_boundary_1(root),
            run_boundary_2(root),
            run_boundary_3(root),
        )


def format_crash_report(reports: tuple[CrashBoundaryReport, ...]) -> str:
    lines = ["=== Child-Process Crash-Recovery Report (Package 3) ==="]
    for r in reports:
        lines.append("")
        lines.append(f"[{'PASS' if r.passed else 'FAIL'}] Boundary: {r.boundary} (child exit_code={r.crash_exit_code})")
        lines.append(f"  1. Before termination: {r.state_before_termination}")
        ac = r.state_after_crash_before_recovery
        lines.append(
            f"  2. Immediately after crash: submissions={ac['submissions']} provider_dispatches={ac['provider_dispatches']} "
            f"provider_bills={ac['provider_bills']} (reconciled={ac['provider_bills_reconciled']}) "
            f"tickets={ac['tickets']} outbox_pending={ac['review_outbox_pending']} "
            f"opt_tasks={ac['optimizer_tasks']} opt_usage_complete={ac['optimizer_usage_complete']} opt_outcomes={ac['optimizer_outcomes']}"
        )
        lines.append(f"  3. Recovery action: {r.recovery_action}")
        fa = r.final_audit
        lines.append(
            f"  4. Final independent audit: submissions={fa['submissions']} provider_dispatches={fa['provider_dispatches']} "
            f"provider_bills={fa['provider_bills']} (reconciled={fa['provider_bills_reconciled']}) "
            f"tickets={fa['tickets']} outbox_pending={fa['review_outbox_pending']} "
            f"opt_tasks={fa['optimizer_tasks']} opt_usage_primary={fa['optimizer_usage_primary']} "
            f"(complete={fa['optimizer_usage_complete']}) opt_outcomes={fa['optimizer_outcomes']}"
        )
    return "\n".join(lines)

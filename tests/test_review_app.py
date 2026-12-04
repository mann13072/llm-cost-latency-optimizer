"""Tests for the persistent ticket-review app: restart durability, privacy boundary,
order-independent review & billing, idempotent reconciliation, and HTTP endpoints.
"""

from __future__ import annotations

import json
import sqlite3
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path

from llm_optimizer.review_app import ReviewConflictError, TicketReviewBackend, create_review_server
from llm_optimizer.stress import run_stress_suite


class TicketReviewAppTests(unittest.TestCase):
    def test_failed_outbox_delivery_is_retried_without_restart(self) -> None:
        import time

        with tempfile.TemporaryDirectory() as tmp:
            app = TicketReviewBackend(tmp, outbox_retry_interval_s=0.05, outbox_retry_min_age_s=0.0)
            try:
                rec, _ = app.submit_ticket("Please refund my invoice.", submission_id="sub_retry_1")
                tid = rec["ticket_id"]
                real = app.workflow.ingest_reviewer_label
                calls = {"n": 0}

                def flaky(**kwargs):
                    calls["n"] += 1
                    if calls["n"] == 1:
                        raise RuntimeError("transient traces.db error")
                    return real(**kwargs)

                app.workflow.ingest_reviewer_label = flaky
                try:
                    app.review_ticket(tid, "billing", expected_review_version=0)
                except RuntimeError:
                    pass
                deadline = time.time() + 5.0
                delivered = 0
                while time.time() < deadline:
                    with app._lock:
                        delivered = app._app_conn.execute(
                            "SELECT delivered FROM review_outbox WHERE ticket_id = ?", (tid,)
                        ).fetchone()["delivered"]
                    if delivered:
                        break
                    time.sleep(0.05)
                self.assertEqual(delivered, 1)
                self.assertGreaterEqual(calls["n"], 2)
            finally:
                app.close()

    def test_silent_async_outcome_failure_is_retried_without_restart(self) -> None:
        import time

        with tempfile.TemporaryDirectory() as tmp:
            app = TicketReviewBackend(tmp, outbox_retry_interval_s=0.15, outbox_retry_min_age_s=0.15)
            try:
                rec, _ = app.submit_ticket("Please refund my invoice.", submission_id="sub_silent_retry_1")
                tid = rec["ticket_id"]
                real_write_batch = app.store.write_batch
                skipped = {"n": 0}

                def flaky_write_batch(items):
                    filtered = []
                    for kind, payload in items:
                        if kind == "outcome" and skipped["n"] == 0:
                            skipped["n"] += 1
                            continue
                        filtered.append((kind, payload))
                    return real_write_batch(filtered) if filtered else 0

                app.store.write_batch = flaky_write_batch
                app.review_ticket(tid, "billing", expected_review_version=0)

                with app._lock:
                    row = app._app_conn.execute(
                        "SELECT event_id, delivered FROM review_outbox WHERE ticket_id = ?", (tid,)
                    ).fetchone()
                event_id = row["event_id"]
                self.assertEqual(skipped["n"], 1)
                self.assertEqual(row["delivered"], 0)
                self.assertFalse(app.store.has_outcome(event_id))

                deadline = time.time() + 5.0
                delivered = 0
                while time.time() < deadline:
                    with app._lock:
                        delivered = app._app_conn.execute(
                            "SELECT delivered FROM review_outbox WHERE event_id = ?", (event_id,)
                        ).fetchone()["delivered"]
                    if delivered:
                        break
                    time.sleep(0.05)
                self.assertEqual(delivered, 1)
                self.assertTrue(app.store.has_outcome(event_id))
            finally:
                app.close()

    def test_definition_of_done_submit_restart_correct_reconcile_reopen(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            secret_msg = "We were charged twice on invoice #99412 for our enterprise renewal."

            # 1. Submit an invoice ticket
            app1 = TicketReviewBackend(data_dir)
            created, created_new = app1.submit_ticket(secret_msg, submission_id="sub_dod_1")
            self.assertTrue(created_new)
            tid = created["ticket_id"]
            self.assertEqual(created["data_source"], "simulated_mock")
            self.assertEqual(created["predicted_queue"], "billing")
            self.assertIsNone(created["confirmed_queue"])
            self.assertEqual(created["review_status"], "pending")
            self.assertEqual(created["billing_status"], "pending")
            self.assertIsNone(created["simulated_total_cost_usd"])
            app1.close()

            # Verify privacy boundary: customer message text MUST NOT exist anywhere in traces.db
            conn = sqlite3.connect(str(data_dir / "traces.db"))
            dump = "\n".join(conn.iterdump())
            conn.close()
            self.assertNotIn("invoice #99412", dump)
            self.assertIn(tid, dump)

            # 2. Restart app -> find ticket still pending review & billing
            app2 = TicketReviewBackend(data_dir)
            listed = app2.list_tickets()
            self.assertEqual(len(listed), 1)
            self.assertEqual(listed[0]["ticket_id"], tid)
            self.assertEqual(listed[0]["review_status"], "pending")
            self.assertEqual(listed[0]["billing_status"], "pending")

            # Correct predicted queue (billing -> shipping); original prediction must be preserved
            corrected = app2.review_ticket(tid, "shipping")
            self.assertEqual(corrected["predicted_queue"], "billing")
            self.assertEqual(corrected["confirmed_queue"], "shipping")
            self.assertFalse(corrected["matched"])
            self.assertIsNotNone(corrected["confirmed_at"])
            self.assertEqual(corrected["billing_status"], "pending")

            # Reconcile bill twice -> charge must be counted once
            billed_once = app2.reconcile_ticket_billing(tid)
            billed_twice = app2.reconcile_ticket_billing(tid)
            self.assertEqual(billed_once["billing_status"], "reconciled")
            self.assertGreater(billed_once["simulated_total_cost_usd"], 0.0)
            self.assertEqual(
                billed_once["simulated_total_cost_usd"],
                billed_twice["simulated_total_cost_usd"],
            )
            self.assertEqual(len(billed_twice["attempts"]), 1)
            app2.close()

            # 3. Reopen after another restart -> durable receipt intact
            app3 = TicketReviewBackend(data_dir)
            receipt = app3.get_ticket_receipt(tid)
            self.assertEqual(receipt["predicted_queue"], "billing")
            self.assertEqual(receipt["confirmed_queue"], "shipping")
            self.assertFalse(receipt["matched"])
            self.assertEqual(receipt["billing_status"], "reconciled")
            self.assertEqual(
                receipt["simulated_total_cost_usd"],
                billed_once["simulated_total_cost_usd"],
            )
            self.assertEqual(len(receipt["attempts"]), 1)
            app3.close()

    def test_reconcile_before_review_order_independence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app = TicketReviewBackend(tmp)
            created, _ = app.submit_ticket("Webhook endpoint receives 502 errors on production API.")
            tid = created["ticket_id"]

            # Reconcile billing FIRST while review is still pending
            billed = app.reconcile_ticket_billing(tid)
            self.assertEqual(billed["billing_status"], "reconciled")
            self.assertEqual(billed["review_status"], "pending")
            self.assertIsNone(billed["confirmed_queue"])
            self.assertGreater(billed["simulated_total_cost_usd"], 0.0)

            # Review SECOND
            reviewed = app.review_ticket(tid, "technical")
            self.assertEqual(reviewed["billing_status"], "reconciled")
            self.assertEqual(reviewed["review_status"], "reviewed")
            self.assertTrue(reviewed["matched"])
            self.assertEqual(reviewed["simulated_total_cost_usd"], billed["simulated_total_cost_usd"])
            app.close()

    def test_http_server_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            server, backend = create_review_server(tmp, host="127.0.0.1", port=0)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base_url = f"http://127.0.0.1:{port}"
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            try:
                # 1. HTML page loads with simulated-mode label
                with opener.open(f"{base_url}/") as resp:
                    html = resp.read().decode("utf-8")
                    self.assertEqual(resp.status, 200)
                    self.assertIn("SIMULATED MOCK CHARGES", html)

                # 2. Submit ticket via POST /api/tickets
                req = urllib.request.Request(
                    f"{base_url}/api/tickets",
                    data=json.dumps({"text": "Need VAT receipt for invoice #42"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with opener.open(req) as resp:
                    self.assertEqual(resp.status, 201)
                    created = json.loads(resp.read().decode("utf-8"))
                tid = created["ticket_id"]
                self.assertEqual(created["predicted_queue"], "billing")
                self.assertEqual(created["billing_status"], "pending")

                # 3. Review via POST /api/tickets/<id>/review
                req_rev = urllib.request.Request(
                    f"{base_url}/api/tickets/{tid}/review",
                    data=json.dumps({"confirmed_queue": "billing"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with opener.open(req_rev) as resp:
                    rev = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(rev["matched"])

                # 4. Reconcile via POST /api/tickets/<id>/reconcile
                req_rec = urllib.request.Request(
                    f"{base_url}/api/tickets/{tid}/reconcile",
                    data=b"{}",
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with opener.open(req_rec) as resp:
                    rec = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(rec["billing_status"], "reconciled")
                self.assertGreater(rec["simulated_total_cost_usd"], 0.0)

                # 5. Fetch receipt via GET /api/tickets/<id>
                with opener.open(f"{base_url}/api/tickets/{tid}") as resp:
                    fetched = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(fetched["ticket_id"], tid)
                self.assertTrue(fetched["matched"])
                self.assertEqual(fetched["billing_status"], "reconciled")
            finally:
                server.shutdown()
                server.server_close()
                backend.close()
                thread.join(timeout=2.0)

    def test_stress_harness_smoke_levels_and_barrier_races_pass(self) -> None:
        report = run_stress_suite(
            levels=(1, 5),
            tickets_per_client=4,
            seed=42,
            max_runtime_s=15.0,
            http_p95_target_ms=500.0,
        )
        self.assertTrue(report.smoke_passed, report.smoke_detail)
        for lv in report.levels:
            self.assertTrue(lv.passed_invariants, f"Level {lv.concurrency} failed audit: {lv.audit}")
            self.assertEqual(lv.db_lock_errors, 0)
            self.assertEqual(lv.audit.lost_acknowledged_tickets, 0)
            self.assertEqual(lv.audit.duplicate_charges, 0)
        for race in report.races:
            self.assertTrue(race.passed, f"Race {race.name} failed: {race.detail}")


if __name__ == "__main__":
    unittest.main()

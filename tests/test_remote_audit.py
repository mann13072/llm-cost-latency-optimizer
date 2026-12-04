"""Tests for auditable remote stress-test manifests and Host A SQLite verification."""

from __future__ import annotations

import json
import sqlite3
import tempfile
import threading
import unittest
from pathlib import Path

from llm_optimizer.review_app import TicketReviewBackend, create_review_server
from llm_optimizer.stress import audit_remote_manifest, format_stress_report, run_stress_suite


class RemoteManifestAuditTests(unittest.TestCase):
    def test_remote_mode_marks_audit_pending_and_host_a_verifies_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            host_a_dir = root / "host_a_data"
            manifest_path = root / "host_b_manifest.json"

            # Start Host A server
            srv, backend = create_review_server(host_a_dir, host="127.0.0.1", port=0)
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                # Host B runs remote stress test and exports manifest
                report = run_stress_suite(
                    levels=(1, 5),
                    tickets_per_client=4,
                    seed=42,
                    max_runtime_s=15.0,
                    http_p95_target_ms=500.0,
                    remote_base_url=f"http://127.0.0.1:{port}",
                    manifest_out=manifest_path,
                )
            finally:
                srv.shutdown()
                srv.server_close()
                backend.close()
                t.join(timeout=2.0)

            # Remote report MUST NOT claim local DB PASS
            self.assertTrue(report.remote_mode)
            self.assertEqual(report.highest_passing_concurrency, 0)
            for lv in report.levels:
                self.assertEqual(lv.audit.status, "pending_host_a_verification")
                self.assertFalse(lv.passed_invariants)
            text = format_stress_report(report)
            self.assertIn("PENDING_AUDIT", text)
            self.assertIn("PENDING_HOST_A_VERIFICATION", text)

            # Host A independently audits the manifest against its SQLite DBs
            audit = audit_remote_manifest(host_a_dir, manifest_path)
            self.assertTrue(audit["passed"], audit)
            self.assertEqual(audit["expected_tickets"], 24)
            self.assertEqual(audit["manifest_tickets"], 24)
            self.assertEqual(audit["expected_requests"], 72)
            self.assertEqual(audit["observed_requests"], 72)
            self.assertEqual(audit["persisted_tickets"], 24)
            self.assertEqual(audit["provider_bills_total"], 24)
            self.assertEqual(audit["missing_or_mismatched_tickets"], 0)
            self.assertEqual(audit["mismatched_reviews"], 0)
            self.assertEqual(audit["duplicate_charges"], 0)
            self.assertEqual(audit["unexplained_provider_bills"], 0)

            # Host A restart check: all 24 receipts still readable
            reopened = TicketReviewBackend(host_a_dir)
            self.assertEqual(len(reopened.list_tickets()), 24)
            reopened.close()

            # Negative test: inject an unjoined provider bill -> Host A audit MUST fail
            conn = sqlite3.connect(str(host_a_dir / "support_app.db"))
            conn.execute(
                """
                INSERT INTO simulated_billing_ledger (
                    provider_request_id, ticket_id, provider, model,
                    predicted_queue, simulated_duration_ms, raw_usage_json, reconciled, reconciled_at
                ) VALUES ('orphan_req_1', 'orphan_tkt_1', 'mock', 'gpt-4o', 'billing', 200.0, '{}', 1, 1000.0)
                """
            )
            conn.commit()
            conn.close()

            failed_audit = audit_remote_manifest(host_a_dir, manifest_path)
            self.assertFalse(failed_audit["passed"])
            self.assertEqual(failed_audit["unexplained_provider_bills"], 1)


if __name__ == "__main__":
    unittest.main()

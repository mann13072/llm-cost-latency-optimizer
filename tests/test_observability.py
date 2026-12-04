"""Tests for Step 6: /healthz, /metrics, X-Request-ID uniqueness, and safe structured JSON logs."""

from __future__ import annotations

import io
import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from typing import Any

from llm_optimizer.auth import AuthConfig
from llm_optimizer.review_app import create_review_server


class ObservabilityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _req(
        self,
        url: str,
        *,
        method: str = "GET",
        body: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[int, dict[str, str], dict[str, Any]]:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        hdrs = dict(headers or {})
        if data is not None:
            hdrs.setdefault("Content-Type", "application/json")
        req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
        try:
            with self.opener.open(req, timeout=5) as resp:
                return resp.status, dict(resp.headers.items()), json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            raw = err.read().decode("utf-8", errors="replace")
            try:
                parsed = json.loads(raw)
            except Exception:
                parsed = {"raw": raw}
            return err.code, dict(err.headers.items()), parsed

    def test_healthz_200_normally_and_503_when_writer_thread_stopped(self) -> None:
        auth = AuthConfig.from_tokens(submitter_tokens=["sub1"], reviewer_tokens=["rev1"])
        log_buf = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp:
            server, backend = create_review_server(tmp, host="127.0.0.1", port=0, auth_config=auth, log_stream=log_buf)
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            base = f"http://127.0.0.1:{port}"
            try:
                # /healthz requires no auth and returns 200 {"status":"ok"}
                st, hdrs, body = self._req(f"{base}/healthz")
                self.assertEqual(st, 200)
                self.assertEqual(body, {"status": "ok"})
                self.assertTrue(hdrs.get("X-Request-ID", "").startswith("req_"))

                # Stop the group-commit writer thread -> /healthz must return 503 with failed=["writer_thread"]
                backend._write_stop.set()
                backend._write_queue.put(None)
                backend._write_thread.join(timeout=3.0)

                st2, _, body2 = self._req(f"{base}/healthz")
                self.assertEqual(st2, 503)
                self.assertEqual(body2, {"status": "unhealthy", "failed": ["writer_thread"]})
            finally:
                server.shutdown()
                server.server_close()
                backend.close()
                t.join(timeout=2.0)

    def test_metrics_auth_roles_and_fields(self) -> None:
        sub_tok = "metrics_sub_tok"
        rev_tok = "metrics_rev_tok"
        auth = AuthConfig.from_tokens(submitter_tokens=[sub_tok], reviewer_tokens=[rev_tok])
        log_buf = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp:
            server, backend = create_review_server(tmp, host="127.0.0.1", port=0, auth_config=auth, log_stream=log_buf)
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            base = f"http://127.0.0.1:{port}"
            try:
                st_no_auth, _, _ = self._req(f"{base}/metrics")
                self.assertEqual(st_no_auth, 401)

                st_sub, _, _ = self._req(f"{base}/metrics", headers={"Authorization": f"Bearer {sub_tok}"})
                self.assertEqual(st_sub, 403)

                st_rev, _, snap = self._req(f"{base}/metrics", headers={"Authorization": f"Bearer {rev_tok}"})
                self.assertEqual(st_rev, 200)
                self.assertIn("requests_by_status_class", snap)
                self.assertGreaterEqual(snap["requests_by_status_class"]["4xx"], 2)
                self.assertIsNotNone(snap["p95_latency_ms"])
                self.assertEqual(snap["count_503"], 0)
                self.assertEqual(snap["outbox_pending"], 0)
                self.assertEqual(snap["outbox_dead"], 0)
                self.assertIsNone(snap["spend_today_usd"])
                self.assertIsNone(snap["daily_spend_cap_usd"])
                self.assertGreaterEqual(snap["uptime_seconds"], 0.0)
            finally:
                server.shutdown()
                server.server_close()
                backend.close()
                t.join(timeout=2.0)

    def test_request_ids_unique_and_structured_logs_never_leak_canary_or_tokens(self) -> None:
        sub_tok = "tok_canary_submitter_secret_8812"
        rev_tok = "tok_canary_reviewer_secret_7712"
        canary_text = "CANARY_SECRET_CUSTOMER_SENTENCE_XYZ_9912 invoice #4040"
        query_canary = "QUERY_CANARY_SECRET_5512"
        auth = AuthConfig.from_tokens(submitter_tokens=[sub_tok], reviewer_tokens=[rev_tok])
        log_buf = io.StringIO()

        with tempfile.TemporaryDirectory() as tmp:
            server, backend = create_review_server(tmp, host="127.0.0.1", port=0, auth_config=auth, log_stream=log_buf)
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            base = f"http://127.0.0.1:{port}"
            try:
                st1, h1, rec = self._req(
                    f"{base}/api/tickets",
                    method="POST",
                    body={"text": canary_text, "submission_id": "obs_sub_1"},
                    headers={"Authorization": f"Bearer {sub_tok}"},
                )
                self.assertEqual(st1, 201)
                tid = rec["ticket_id"]

                st2, h2, _ = self._req(
                    f"{base}/api/tickets/{tid}/review",
                    method="POST",
                    body={"confirmed_queue": "billing"},
                    headers={"Authorization": f"Bearer {rev_tok}"},
                )
                self.assertEqual(st2, 200)

                st3, h3, _ = self._req(
                    f"{base}/api/tickets/{tid}?leak={query_canary}",
                    headers={"Authorization": f"Bearer {rev_tok}"},
                )
                self.assertEqual(st3, 200)

                req_ids = [h1.get("X-Request-ID"), h2.get("X-Request-ID"), h3.get("X-Request-ID")]
                self.assertEqual(len(set(req_ids)), 3)
                for rid in req_ids:
                    self.assertIsNotNone(rid)
                    self.assertTrue(str(rid).startswith("req_"))
            finally:
                server.shutdown()
                server.server_close()
                backend.close()
                t.join(timeout=2.0)

            raw_logs = log_buf.getvalue()
            for secret in (canary_text, "CANARY_SECRET_CUSTOMER_SENTENCE_XYZ_9912", sub_tok, rev_tok, query_canary, tid):
                self.assertNotIn(secret, raw_logs)

            lines = [json.loads(line) for line in raw_logs.strip().splitlines()]
            self.assertEqual(len(lines), 3)
            self.assertEqual([ln["route"] for ln in lines], ["/api/tickets", "/api/tickets/{id}/review", "/api/tickets/{id}"])
            for ln in lines:
                self.assertTrue(ln["ts"].endswith("Z"))
                self.assertIn("request_id", ln)
                self.assertIn("method", ln)
                self.assertIn("status", ln)
                self.assertIn("duration_ms", ln)


if __name__ == "__main__":
    unittest.main()

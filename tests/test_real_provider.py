"""Tests for Step 4: real provider path, daily spend cap, failure safety, and key isolation.

All tests run exclusively against a local fake OpenAI-style HTTP server on 127.0.0.1.
No real network calls are ever made.
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import sqlite3
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from llm_optimizer.accounting import PriceBook
from llm_optimizer.pilot import build_ticket_prompt_builder
from llm_optimizer.real_provider import ProviderConfig, estimate_max_call_cost_usd
from llm_optimizer.review_app import TicketReviewBackend, create_review_server


class _FakeOpenAIServer:
    """Local 127.0.0.1 fake OpenAI /v1/chat/completions server for deterministic testing."""

    def __init__(
        self,
        *,
        fail_first_n: int = 0,
        delay_s: float = 0.0,
        prompt_tokens: int = 300,
        completion_tokens: int = 64,
        raw_usage_override: dict[str, Any] | None = None,
    ) -> None:
        self.fail_first_n = fail_first_n
        self.delay_s = delay_s
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.raw_usage_override = raw_usage_override
        self._lock = threading.Lock()
        self.request_count = 0
        self._seq = 0
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.base_url: str = ""

    def __enter__(self) -> _FakeOpenAIServer:
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or "0")
                _ = self.rfile.read(length) if length > 0 else b""
                if parent.delay_s > 0:
                    time.sleep(parent.delay_s)
                with parent._lock:
                    parent.request_count += 1
                    n = parent.request_count
                    parent._seq += 1
                    req_id = f"fake_openai_req_{parent._seq:04d}"

                if n <= parent.fail_first_n:
                    body = json.dumps({"error": {"message": "synthetic upstream 500"}}).encode("utf-8")
                    self.send_response(HTTPStatus.INTERNAL_SERVER_ERROR)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.send_header("x-request-id", req_id)
                    self.end_headers()
                    self.wfile.write(body)
                    return

                payload = {
                    "id": req_id,
                    "model": "gpt-4o-2024-08-06",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": json.dumps({"queue": "billing", "confidence": 0.99}),
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": (
                        parent.raw_usage_override
                        if parent.raw_usage_override is not None
                        else {
                            "prompt_tokens": parent.prompt_tokens,
                            "completion_tokens": parent.completion_tokens,
                            "total_tokens": parent.prompt_tokens + parent.completion_tokens,
                        }
                    ),
                }
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("x-request-id", req_id)
                self.end_headers()
                self.wfile.write(raw)

        class _Srv(ThreadingHTTPServer):
            daemon_threads = True

        self._server = _Srv(("127.0.0.1", 0), _Handler)
        port = self._server.server_address[1]
        self.base_url = f"http://127.0.0.1:{port}/v1"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2.0)


class RealProviderTests(unittest.TestCase):
    CANARY_KEY = "sk-test-canary-never-leak-987654321"

    def setUp(self) -> None:
        self._orig_no_proxy = os.environ.get("NO_PROXY")
        self._orig_no_proxy_l = os.environ.get("no_proxy")
        os.environ["NO_PROXY"] = "127.0.0.1,localhost"
        os.environ["no_proxy"] = "127.0.0.1,localhost"
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def tearDown(self) -> None:
        if self._orig_no_proxy is None:
            os.environ.pop("NO_PROXY", None)
        else:
            os.environ["NO_PROXY"] = self._orig_no_proxy
        if self._orig_no_proxy_l is None:
            os.environ.pop("no_proxy", None)
        else:
            os.environ["no_proxy"] = self._orig_no_proxy_l

    def _post(self, url: str, body: dict[str, Any]) -> tuple[int, dict[str, Any], bytes]:
        raw = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(url, data=raw, headers={"Content-Type": "application/json"}, method="POST")
        try:
            with self.opener.open(req, timeout=10) as resp:
                data = resp.read()
                return resp.status, json.loads(data.decode("utf-8")), data
        except urllib.error.HTTPError as err:
            data = err.read()
            try:
                parsed = json.loads(data.decode("utf-8"))
            except Exception:
                parsed = {"raw": data.decode("utf-8", errors="replace")}
            return err.code, parsed, data

    def _make_cfg(self, base_url: str, cap_usd: float) -> ProviderConfig:
        return ProviderConfig.from_env(
            {
                "LLM_OPT_PROVIDER": "openai",
                "LLM_OPT_MODEL": "gpt-4o",
                "LLM_OPT_DAILY_SPEND_CAP_USD": str(cap_usd),
                "LLM_OPT_PROVIDER_BASE_URL": base_url,
                "OPENAI_API_KEY": self.CANARY_KEY,
            }
        )

    def test_refuses_to_start_when_real_provider_missing_cap_or_model_or_key(self) -> None:
        with self.assertRaises(ValueError):
            ProviderConfig.from_env(
                {
                    "LLM_OPT_PROVIDER": "openai",
                    "LLM_OPT_MODEL": "gpt-4o",
                    "OPENAI_API_KEY": self.CANARY_KEY,
                }
            )
        with self.assertRaises(ValueError):
            ProviderConfig.from_env(
                {
                    "LLM_OPT_PROVIDER": "openai",
                    "LLM_OPT_MODEL": "gpt-4o",
                    "LLM_OPT_DAILY_SPEND_CAP_USD": "0",
                    "OPENAI_API_KEY": self.CANARY_KEY,
                }
            )
        with self.assertRaises(ValueError):
            ProviderConfig.from_env(
                {
                    "LLM_OPT_PROVIDER": "openai",
                    "LLM_OPT_DAILY_SPEND_CAP_USD": "1.0",
                    "OPENAI_API_KEY": self.CANARY_KEY,
                }
            )
        with self.assertRaises(ValueError):
            ProviderConfig.from_env(
                {
                    "LLM_OPT_PROVIDER": "anthropic",
                    "LLM_OPT_MODEL": "claude-3-5-haiku-latest",
                    "LLM_OPT_DAILY_SPEND_CAP_USD": "1.0",
                }
            )

    def test_real_provider_success_10_tickets_reconcile_and_audit(self) -> None:
        with _FakeOpenAIServer(prompt_tokens=300, completion_tokens=64) as fake, tempfile.TemporaryDirectory() as tmp:
            cfg = self._make_cfg(fake.base_url, cap_usd=1.0)
            server, backend = create_review_server(tmp, host="127.0.0.1", port=0, provider_config=cfg)
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            base = f"http://127.0.0.1:{port}"
            try:
                for i in range(10):
                    st, rec, raw = self._post(
                        f"{base}/api/tickets",
                        {"text": f"Charged twice on invoice #{1000 + i}", "submission_id": f"real_s_{i}"},
                    )
                    self.assertEqual(st, 201)
                    self.assertNotIn(self.CANARY_KEY.encode("utf-8"), raw)
                    tid = rec["ticket_id"]
                    self.assertEqual(rec["billing_status"], "pending")

                    st_rev, rev, _ = self._post(f"{base}/api/tickets/{tid}/review", {"confirmed_queue": "billing"})
                    self.assertEqual(st_rev, 200)
                    self.assertTrue(rev["matched"])

                    st_rec, billed, _ = self._post(f"{base}/api/tickets/{tid}/reconcile", {})
                    self.assertEqual(st_rec, 200)
                    self.assertEqual(billed["billing_status"], "reconciled")
                    self.assertAlmostEqual(billed["simulated_total_cost_usd"], 0.00139, places=6)

                self.assertEqual(fake.request_count, 10)
            finally:
                server.shutdown()
                server.server_close()
                backend.close()
                t.join(timeout=2.0)

            app_conn = sqlite3.connect(str(Path(tmp) / "support_app.db"))
            trace_conn = sqlite3.connect(str(Path(tmp) / "traces.db"))
            try:
                self.assertEqual(app_conn.execute("SELECT COUNT(*) FROM support_tickets").fetchone()[0], 10)
                self.assertEqual(app_conn.execute("SELECT COUNT(*) FROM simulated_billing_ledger WHERE reconciled=1").fetchone()[0], 10)
                self.assertEqual(app_conn.execute("SELECT COUNT(*) FROM provider_spend").fetchone()[0], 10)
                self.assertEqual(trace_conn.execute("SELECT COUNT(*) FROM usage WHERE is_primary_billing=1 AND usage_completeness='complete'").fetchone()[0], 10)
            finally:
                app_conn.close()
                trace_conn.close()

    def test_real_provider_daily_spend_cap_blocks_fourth_call(self) -> None:
        # 400 prompt + 64 completion on gpt-4o = $0.00164/call. Cap = $0.0051 allows 3 calls ($0.00492), blocks 4th.
        with _FakeOpenAIServer(prompt_tokens=400, completion_tokens=64) as fake, tempfile.TemporaryDirectory() as tmp:
            cfg = self._make_cfg(fake.base_url, cap_usd=0.0051)
            server, backend = create_review_server(tmp, host="127.0.0.1", port=0, provider_config=cfg)
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            base = f"http://127.0.0.1:{port}"
            try:
                for i in range(3):
                    st, _, _ = self._post(
                        f"{base}/api/tickets",
                        {"text": f"Invoice #{i} double charge", "submission_id": f"cap_s_{i}"},
                    )
                    self.assertEqual(st, 201)

                st4, body4, raw4 = self._post(
                    f"{base}/api/tickets",
                    {"text": "Invoice #4 double charge", "submission_id": "cap_s_3"},
                )
                self.assertEqual(st4, 503)
                self.assertEqual(body4, {"error": "daily spend cap reached", "retryable": False})
                self.assertNotIn(self.CANARY_KEY.encode("utf-8"), raw4)
                self.assertEqual(fake.request_count, 3)
            finally:
                server.shutdown()
                server.server_close()
                backend.close()
                t.join(timeout=2.0)

    def test_real_provider_concurrent_20_threads_cap_overshoot_bounded(self) -> None:
        # Cap allows ~5 calls ($0.0084 / $0.00164 = 5.12). 20 concurrent threads must send <= 6 requests.
        with _FakeOpenAIServer(prompt_tokens=400, completion_tokens=64, delay_s=0.03) as fake, tempfile.TemporaryDirectory() as tmp:
            cfg = self._make_cfg(fake.base_url, cap_usd=0.0084)
            server, backend = create_review_server(tmp, host="127.0.0.1", port=0, provider_config=cfg)
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            base = f"http://127.0.0.1:{port}"
            try:
                barrier = threading.Barrier(20)

                def worker(idx: int) -> int:
                    barrier.wait()
                    st, _, _ = self._post(
                        f"{base}/api/tickets",
                        {"text": f"Concurrent invoice #{idx}", "submission_id": f"conc_cap_{idx}"},
                    )
                    return st

                with concurrent.futures.ThreadPoolExecutor(max_workers=20) as ex:
                    statuses = list(ex.map(worker, range(20)))

                ok_count = statuses.count(201)
                cap_count = statuses.count(503)
                self.assertEqual(ok_count + cap_count, 20)
                self.assertGreaterEqual(ok_count, 1)
                self.assertLessEqual(fake.request_count, 6)
                self.assertEqual(ok_count, fake.request_count)
            finally:
                server.shutdown()
                server.server_close()
                backend.close()
                t.join(timeout=2.0)

            app_conn = sqlite3.connect(str(Path(tmp) / "support_app.db"))
            trace_conn = sqlite3.connect(str(Path(tmp) / "traces.db"))
            try:
                t_count = app_conn.execute("SELECT COUNT(*) FROM support_tickets").fetchone()[0]
                s_count = app_conn.execute("SELECT COUNT(*) FROM provider_spend").fetchone()[0]
                primary_attempts = [
                    r[0]
                    for r in trace_conn.execute("SELECT attempt_id FROM usage WHERE is_primary_billing=1").fetchall()
                ]
                self.assertEqual(t_count, ok_count)
                self.assertEqual(s_count, ok_count)
                self.assertEqual(len(primary_attempts), len(set(primary_attempts)))
            finally:
                app_conn.close()
                trace_conn.close()

    def test_real_provider_cap_persists_across_restart(self) -> None:
        with _FakeOpenAIServer(prompt_tokens=400, completion_tokens=64) as fake, tempfile.TemporaryDirectory() as tmp:
            cfg = self._make_cfg(fake.base_url, cap_usd=0.0051)

            # First process: exhaust the 3-call cap
            app1 = TicketReviewBackend(tmp, provider_config=cfg)
            try:
                for i in range(3):
                    app1.submit_ticket(f"Invoice #{i} billed twice", submission_id=f"rst_cap_{i}")
            finally:
                app1.close()
            self.assertEqual(fake.request_count, 3)

            # Restart backend on same data_dir: cap must still block 4th call
            server, backend = create_review_server(tmp, host="127.0.0.1", port=0, provider_config=cfg)
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            try:
                st, body, _ = self._post(
                    f"http://127.0.0.1:{port}/api/tickets",
                    {"text": "Invoice #4 after restart", "submission_id": "rst_cap_3"},
                )
                self.assertEqual(st, 503)
                self.assertEqual(body, {"error": "daily spend cap reached", "retryable": False})
                self.assertEqual(fake.request_count, 3)
            finally:
                server.shutdown()
                server.server_close()
                backend.close()
                t.join(timeout=2.0)

    def test_real_provider_retries_500_then_resubmit_succeeds_without_double_charge(self) -> None:
        # Fake server fails first 3 requests with HTTP 500, succeeds on 4th.
        # Default policy retry_budget=1 (2 attempts per submit):
        # - Submit 1 makes 2 attempts (both 500) -> HTTP 502 generic error, journal cleaned up.
        # - Resubmit with SAME submission_id makes attempt 3 (500) + retry attempt 4 (200) -> HTTP 201!
        # - Repeat submit with SAME submission_id -> HTTP 200 idempotent, 0 extra provider calls.
        with _FakeOpenAIServer(fail_first_n=3, prompt_tokens=300, completion_tokens=64) as fake, tempfile.TemporaryDirectory() as tmp:
            cfg = self._make_cfg(fake.base_url, cap_usd=1.0)
            server, backend = create_review_server(tmp, host="127.0.0.1", port=0, provider_config=cfg)
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            base = f"http://127.0.0.1:{port}"
            try:
                st1, body1, raw1 = self._post(
                    f"{base}/api/tickets",
                    {"text": "Double charge on invoice #500", "submission_id": "sub_retry_500"},
                )
                self.assertEqual(st1, 502)
                self.assertEqual(body1, {"error": "Upstream provider request failed."})
                self.assertNotIn(b"synthetic upstream 500", raw1)
                self.assertNotIn(self.CANARY_KEY.encode("utf-8"), raw1)
                self.assertEqual(fake.request_count, 2)

                st2, body2, _ = self._post(
                    f"{base}/api/tickets",
                    {"text": "Double charge on invoice #500", "submission_id": "sub_retry_500"},
                )
                self.assertEqual(st2, 201)
                self.assertEqual(fake.request_count, 4)
                tid = body2["ticket_id"]

                st3, body3, _ = self._post(
                    f"{base}/api/tickets",
                    {"text": "Double charge on invoice #500", "submission_id": "sub_retry_500"},
                )
                self.assertEqual(st3, 200)
                self.assertEqual(body3["ticket_id"], tid)
                self.assertEqual(fake.request_count, 4)
            finally:
                server.shutdown()
                server.server_close()
                backend.close()
                t.join(timeout=2.0)

            app_conn = sqlite3.connect(str(Path(tmp) / "support_app.db"))
            try:
                self.assertEqual(app_conn.execute("SELECT COUNT(*) FROM support_tickets").fetchone()[0], 1)
                self.assertEqual(app_conn.execute("SELECT COUNT(*) FROM simulated_billing_ledger").fetchone()[0], 1)
                self.assertEqual(app_conn.execute("SELECT COUNT(*) FROM provider_spend").fetchone()[0], 1)
            finally:
                app_conn.close()

    def test_real_provider_api_key_never_leaks_to_responses_logs_or_data_dir(self) -> None:
        with _FakeOpenAIServer(fail_first_n=1, prompt_tokens=400, completion_tokens=64) as fake, tempfile.TemporaryDirectory() as tmp:
            cfg = self._make_cfg(fake.base_url, cap_usd=0.0018)
            self.assertNotIn(self.CANARY_KEY, repr(cfg))

            server, backend = create_review_server(tmp, host="127.0.0.1", port=0, provider_config=cfg)
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            base = f"http://127.0.0.1:{port}"
            try:
                # 1st attempt fails 500, retry succeeds 200 -> 1 bill
                st1, _, raw1 = self._post(
                    f"{base}/api/tickets",
                    {"text": "Invoice #1 leak check", "submission_id": "leak_1"},
                )
                self.assertEqual(st1, 201)
                self.assertNotIn(self.CANARY_KEY.encode("utf-8"), raw1)

                # 2nd submit hits cap -> 503
                st2, _, raw2 = self._post(
                    f"{base}/api/tickets",
                    {"text": "Invoice #2 leak check", "submission_id": "leak_2"},
                )
                self.assertEqual(st2, 503)
                self.assertNotIn(self.CANARY_KEY.encode("utf-8"), raw2)
            finally:
                server.shutdown()
                server.server_close()
                backend.close()
                t.join(timeout=2.0)

            needle = self.CANARY_KEY.encode("utf-8")
            for p in Path(tmp).rglob("*"):
                if p.is_file():
                    self.assertNotIn(needle, p.read_bytes(), f"API key leaked into {p}")

    def test_refuses_to_start_when_model_not_in_price_book(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            ProviderConfig.from_env(
                {
                    "LLM_OPT_PROVIDER": "openai",
                    "LLM_OPT_MODEL": "gpt-99-unpriced",
                    "LLM_OPT_DAILY_SPEND_CAP_USD": "1.0",
                    "OPENAI_API_KEY": self.CANARY_KEY,
                }
            )
        msg = str(ctx.exception)
        self.assertIn("gpt-99-unpriced", msg)
        self.assertNotIn(self.CANARY_KEY, msg)

    def test_unpriced_usage_records_estimated_max_cost_not_zero(self) -> None:
        msg = "Charged twice on invoice #7777"
        with _FakeOpenAIServer(raw_usage_override={"unrecognized_metric": 42}) as fake, tempfile.TemporaryDirectory() as tmp:
            cfg = self._make_cfg(fake.base_url, cap_usd=1.0)
            app = TicketReviewBackend(tmp, provider_config=cfg)
            try:
                rec, created_new = app.submit_ticket(msg, submission_id="unpriced_usage_1")
                self.assertTrue(created_new)
                tid = rec["ticket_id"]
                built = build_ticket_prompt_builder().build(
                    "ticket_v1_dynamic_prefix",
                    {"ticket_id": tid, "tenant_scope": "local_pilot", "text": msg},
                )
                expected_est = estimate_max_call_cost_usd(
                    price_book=PriceBook.default(),
                    provider="openai",
                    model="gpt-4o",
                    estimated_input_tokens=built.estimated_input_tokens,
                    max_output_tokens=64,
                )
            finally:
                app.close()

            conn = sqlite3.connect(str(Path(tmp) / "support_app.db"))
            try:
                rows = conn.execute("SELECT cost_usd FROM provider_spend").fetchall()
                self.assertEqual(len(rows), 1)
                recorded_cost = float(rows[0][0])
                self.assertGreater(recorded_cost, 0.0)
                self.assertAlmostEqual(recorded_cost, expected_est, places=9)
            finally:
                conn.close()

    def test_custom_pricing_unlisted_model_serves_5_tickets_and_reconciles(self) -> None:
        # 500 prompt tokens @ $4.00/1M = $0.0020; 100 completion tokens @ $12.00/1M = $0.0012 -> $0.0032/call
        with _FakeOpenAIServer(prompt_tokens=500, completion_tokens=100) as fake, tempfile.TemporaryDirectory() as tmp:
            cfg = ProviderConfig.from_env(
                {
                    "LLM_OPT_PROVIDER": "openai",
                    "LLM_OPT_MODEL": "custom-model-x",
                    "LLM_OPT_DAILY_SPEND_CAP_USD": "1.0",
                    "LLM_OPT_PROVIDER_BASE_URL": fake.base_url,
                    "OPENAI_API_KEY": self.CANARY_KEY,
                    "LLM_OPT_PRICE_INPUT_PER_1M": "4.0",
                    "LLM_OPT_PRICE_OUTPUT_PER_1M": "12.0",
                }
            )
            server, backend = create_review_server(tmp, host="127.0.0.1", port=0, provider_config=cfg)
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            base = f"http://127.0.0.1:{port}"
            try:
                expected_per_call = (500 / 1_000_000.0) * 4.0 + (100 / 1_000_000.0) * 12.0
                for i in range(5):
                    st, rec, _ = self._post(
                        f"{base}/api/tickets",
                        {"text": f"Custom pricing invoice #{i}", "submission_id": f"cust_s_{i}"},
                    )
                    self.assertEqual(st, 201)
                    tid = rec["ticket_id"]

                    st_rec, billed, _ = self._post(f"{base}/api/tickets/{tid}/reconcile", {})
                    self.assertEqual(st_rec, 200)
                    self.assertEqual(billed["billing_status"], "reconciled")
                    self.assertAlmostEqual(billed["simulated_total_cost_usd"], expected_per_call, places=8)
            finally:
                server.shutdown()
                server.server_close()
                backend.close()
                t.join(timeout=2.0)

            conn = sqlite3.connect(str(Path(tmp) / "support_app.db"))
            try:
                count, total_spend = conn.execute(
                    "SELECT COUNT(*), SUM(cost_usd) FROM provider_spend"
                ).fetchone()
                self.assertEqual(count, 5)
                self.assertAlmostEqual(float(total_spend), 5 * expected_per_call, places=8)
            finally:
                conn.close()

    def test_custom_pricing_refuses_when_only_one_price_var_set(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            ProviderConfig.from_env(
                {
                    "LLM_OPT_PROVIDER": "openai",
                    "LLM_OPT_MODEL": "custom-model-x",
                    "LLM_OPT_DAILY_SPEND_CAP_USD": "1.0",
                    "OPENAI_API_KEY": self.CANARY_KEY,
                    "LLM_OPT_PRICE_INPUT_PER_1M": "4.0",
                }
            )
        msg = str(ctx.exception)
        self.assertIn("custom-model-x", msg)
        self.assertNotIn(self.CANARY_KEY, msg)

    def test_custom_pricing_refuses_non_positive_price(self) -> None:
        for bad_val in ("0", "-2.5", "nan", "inf"):
            with self.assertRaises(ValueError) as ctx:
                ProviderConfig.from_env(
                    {
                        "LLM_OPT_PROVIDER": "openai",
                        "LLM_OPT_MODEL": "custom-model-x",
                        "LLM_OPT_DAILY_SPEND_CAP_USD": "1.0",
                        "OPENAI_API_KEY": self.CANARY_KEY,
                        "LLM_OPT_PRICE_INPUT_PER_1M": bad_val,
                        "LLM_OPT_PRICE_OUTPUT_PER_1M": "12.0",
                    }
                )
            self.assertIn("custom-model-x", str(ctx.exception))
            self.assertNotIn(self.CANARY_KEY, str(ctx.exception))

    def test_default_book_model_ignores_custom_price_vars(self) -> None:
        cfg = ProviderConfig.from_env(
            {
                "LLM_OPT_PROVIDER": "openai",
                "LLM_OPT_MODEL": "gpt-4o",
                "LLM_OPT_DAILY_SPEND_CAP_USD": "1.0",
                "OPENAI_API_KEY": self.CANARY_KEY,
                "LLM_OPT_PRICE_INPUT_PER_1M": "999.0",
                "LLM_OPT_PRICE_OUTPUT_PER_1M": "999.0",
                "LLM_OPT_PRICE_CACHED_INPUT_PER_1M": "999.0",
            }
        )
        self.assertIsNone(cfg.custom_pricing)
        pricing = cfg.build_price_book().get("v1", "openai", "gpt-4o")
        assert pricing is not None
        self.assertEqual(pricing.input_ordinary_per_1m, 2.50)
        self.assertEqual(pricing.output_per_1m, 10.00)


if __name__ == "__main__":
    unittest.main()

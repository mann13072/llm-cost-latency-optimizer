"""Tests for Feature 1 (role-based hashed token auth) and Feature 2 (safe defaults)."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request

from llm_optimizer.auth import AuthConfig, hash_token, is_loopback_host
from llm_optimizer.review_app import create_review_server
from llm_optimizer.stress import format_stress_report, run_stress_suite


class AuthAndSecurityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _request(
        self,
        url: str,
        *,
        method: str = "GET",
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[int, dict[str, str], bytes]:
        hdrs = dict(headers or {})
        if body is not None and "Content-Type" not in hdrs:
            hdrs["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=body, headers=hdrs, method=method)
        try:
            with self.opener.open(req, timeout=5) as resp:
                return resp.status, dict(resp.headers.items()), resp.read()
        except urllib.error.HTTPError as err:
            return err.code, dict(err.headers.items()), err.read()

    def test_auth_config_hashes_only_and_never_exposes_plaintext(self) -> None:
        secret_sub = "super-secret-submitter-token-xyz"
        secret_rev = "super-secret-reviewer-token-abc"
        cfg = AuthConfig.from_env(
            {
                "LLM_OPT_SUBMITTER_TOKENS": secret_sub,
                "LLM_OPT_REVIEWER_TOKEN_HASHES": hash_token(secret_rev),
            }
        )
        self.assertTrue(cfg.enabled)
        self.assertNotIn(secret_sub, repr(cfg))
        self.assertNotIn(secret_rev, repr(cfg))
        self.assertNotIn(hash_token(secret_sub), repr(cfg))
        self.assertIn(hash_token(secret_sub), cfg.submitter_hashes)
        self.assertIn(hash_token(secret_rev), cfg.reviewer_hashes)
        self.assertEqual(cfg.authenticate(secret_sub), frozenset({"submitter"}))
        self.assertEqual(cfg.authenticate(secret_rev), frozenset({"reviewer"}))
        self.assertIsNone(cfg.authenticate("wrong-token"))

    def test_refuses_non_loopback_without_auth(self) -> None:
        self.assertTrue(is_loopback_host("127.0.0.1"))
        self.assertTrue(is_loopback_host("localhost"))
        self.assertTrue(is_loopback_host("::1"))
        self.assertFalse(is_loopback_host("0.0.0.0"))
        self.assertFalse(is_loopback_host("192.168.0.102"))

        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                create_review_server(tmp, host="0.0.0.0", port=0, auth_config=AuthConfig())
            with self.assertRaises(ValueError):
                create_review_server(tmp, host="192.168.1.10", port=0, auth_config=AuthConfig())

    def test_role_enforcement_401_403_security_headers_and_413(self) -> None:
        sub_tok = "tok_submitter_secret_01"
        rev_tok = "tok_reviewer_secret_02"
        auth = AuthConfig.from_tokens(submitter_tokens=[sub_tok], reviewer_tokens=[rev_tok])

        with tempfile.TemporaryDirectory() as tmp:
            server, backend = create_review_server(
                tmp,
                host="127.0.0.1",
                port=0,
                auth_config=auth,
                max_body_bytes=256,
            )
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{port}"
            try:
                # 1. Missing token -> 401 on HTML and API
                st, hdrs, raw = self._request(f"{base}/")
                self.assertEqual(st, 401)
                self.assertEqual(hdrs.get("X-Content-Type-Options"), "nosniff")
                self.assertEqual(hdrs.get("X-Frame-Options"), "DENY")

                st, _, _ = self._request(f"{base}/api/tickets")
                self.assertEqual(st, 401)

                st, _, raw = self._request(
                    f"{base}/api/tickets",
                    method="POST",
                    body=json.dumps({"text": "Refund invoice #1"}).encode("utf-8"),
                    headers={"Authorization": "Bearer invalid-secret-token"},
                )
                self.assertEqual(st, 401)
                self.assertNotIn(b"invalid-secret-token", raw)

                # 2. Submitter token via Bearer -> 200 on HTML, 201 on submit
                st, hdrs, _ = self._request(f"{base}/", headers={"Authorization": f"Bearer {sub_tok}"})
                self.assertEqual(st, 200)
                self.assertEqual(hdrs.get("X-Frame-Options"), "DENY")
                self.assertEqual(hdrs.get("Referrer-Policy"), "no-referrer")
                self.assertIn("default-src 'self'", hdrs.get("Content-Security-Policy", ""))

                st, hdrs, raw = self._request(
                    f"{base}/api/tickets",
                    method="POST",
                    body=json.dumps({"text": "Charged twice on invoice #101", "submission_id": "auth_s1"}).encode("utf-8"),
                    headers={"X-API-Key": sub_tok},
                )
                self.assertEqual(st, 201)
                self.assertEqual(hdrs.get("Cache-Control"), "no-store")
                tid = json.loads(raw.decode("utf-8"))["ticket_id"]

                # 3. Submitter token gets 403 on review and reconcile
                st, _, _ = self._request(
                    f"{base}/api/tickets/{tid}/review",
                    method="POST",
                    body=json.dumps({"confirmed_queue": "billing"}).encode("utf-8"),
                    headers={"Authorization": f"Bearer {sub_tok}"},
                )
                self.assertEqual(st, 403)

                st, _, _ = self._request(
                    f"{base}/api/tickets/{tid}/reconcile",
                    method="POST",
                    body=b"{}",
                    headers={"Authorization": f"Bearer {sub_tok}"},
                )
                self.assertEqual(st, 403)

                # 4. Reviewer token gets 403 on submit, 200 on review and reconcile
                st, _, _ = self._request(
                    f"{base}/api/tickets",
                    method="POST",
                    body=json.dumps({"text": "Another ticket"}).encode("utf-8"),
                    headers={"Authorization": f"Bearer {rev_tok}"},
                )
                self.assertEqual(st, 403)

                st, _, _ = self._request(
                    f"{base}/api/tickets/{tid}/review",
                    method="POST",
                    body=json.dumps({"confirmed_queue": "billing"}).encode("utf-8"),
                    headers={"Authorization": f"Bearer {rev_tok}"},
                )
                self.assertEqual(st, 200)

                st, _, _ = self._request(
                    f"{base}/api/tickets/{tid}/reconcile",
                    method="POST",
                    body=b"{}",
                    headers={"X-API-Key": rev_tok},
                )
                self.assertEqual(st, 200)

                # 5. Oversized body -> 413 Payload Too Large
                big_body = json.dumps({"text": "x" * 500}).encode("utf-8")
                st, _, _ = self._request(
                    f"{base}/api/tickets",
                    method="POST",
                    body=big_body,
                    headers={"Authorization": f"Bearer {sub_tok}"},
                )
                self.assertEqual(st, 413)
            finally:
                server.shutdown()
                server.server_close()
                backend.close()
                thread.join(timeout=2.0)

    def test_stress_client_wrong_tokens_counted_as_401_403_not_network_errors(self) -> None:
        good_sub = "stress_good_submitter_tok"
        good_rev = "stress_good_reviewer_tok"
        bad_sub = "stress_bad_submitter_tok"
        bad_rev = "stress_bad_reviewer_tok"
        auth = AuthConfig.from_tokens(submitter_tokens=[good_sub], reviewer_tokens=[good_rev])

        with tempfile.TemporaryDirectory() as tmp:
            server, backend = create_review_server(tmp, host="127.0.0.1", port=0, auth_config=auth)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{port}"
            try:
                # Wrong tokens -> 401 counted, 0 network errors
                rep_401 = run_stress_suite(
                    levels=(1,),
                    tickets_per_client=2,
                    seed=7,
                    remote_base_url=base,
                    submitter_token=bad_sub,
                    reviewer_token=bad_rev,
                )
                lv_401 = rep_401.levels[0]
                self.assertEqual(lv_401.network_errors, 0)
                self.assertEqual(lv_401.status_counts.get("401", 0), 2)

                # Submitter token used for reviewer actions -> 403 counted, 0 network errors
                rep_403 = run_stress_suite(
                    levels=(1,),
                    tickets_per_client=2,
                    seed=8,
                    remote_base_url=base,
                    submitter_token=good_sub,
                    reviewer_token=good_sub,
                )
                lv_403 = rep_403.levels[0]
                self.assertEqual(lv_403.network_errors, 0)
                self.assertEqual(lv_403.status_counts.get("201", 0), 2)
                self.assertEqual(lv_403.status_counts.get("403", 0), 4)

                # Tokens must never appear in report output or JSON
                rendered = format_stress_report(rep_401) + json.dumps(rep_401.to_dict())
                rendered += format_stress_report(rep_403) + json.dumps(rep_403.to_dict())
                for secret in (good_sub, good_rev, bad_sub, bad_rev):
                    self.assertNotIn(secret, rendered)
            finally:
                server.shutdown()
                server.server_close()
                backend.close()
                thread.join(timeout=2.0)


if __name__ == "__main__":
    unittest.main()

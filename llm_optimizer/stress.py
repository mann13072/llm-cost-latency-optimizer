"""Bounded HTTP stress-test harness for the persistent ticket-review app (Packages 1 & 2).

Exercises normal HTTP endpoints across:
1. Single-ticket smoke test with full server restart.
2. Independent concurrent client traffic (e.g., 1, 5, 20 clients) with real HTTP timing.
3. Synchronized barrier contention races (duplicate submission, conflicting reviews,
   simultaneous billing reconciliation, disconnect+retry, and capacity saturation).
4. Independent SQLite audit verifying zero lost tickets, duplicate charges, silent
   review overwrites, or unexplained attempts.
"""

from __future__ import annotations

import json
import os
import random
import socket
import sqlite3
import ssl
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from llm_optimizer.diagnostics import compute_distribution
from llm_optimizer.review_app import create_review_server

_MESSAGES = (
    ("I was charged twice on invoice #{n} for our annual plan.", "billing"),
    ("Webhook endpoint returns 502 errors on event #{n}.", "technical"),
    ("User locked out of MFA after phone swap on ticket #{n}.", "account"),
    ("Hardware terminal parcel #{n} is stuck in customs.", "shipping"),
)


def _build_opener(ca_file: str | Path | None = None) -> urllib.request.OpenerDirector:
    handlers: list[urllib.request.BaseHandler] = [urllib.request.ProxyHandler({})]
    if ca_file is not None:
        ctx = ssl.create_default_context(cafile=str(ca_file))
        handlers.append(urllib.request.HTTPSHandler(context=ctx))
    return urllib.request.build_opener(*handlers)


def _http_json(
    opener: urllib.request.OpenerDirector,
    method: str,
    url: str,
    payload: dict[str, Any] | None = None,
    *,
    timeout_s: float = 10.0,
    bearer_token: str | None = None,
) -> tuple[int, dict[str, Any], float, str | None]:
    """Execute one HTTP JSON request and return (status, body_dict, elapsed_ms, error_str)."""
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    if bearer_token:
        headers["Authorization"] = f"Bearer {bearer_token}"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    t0 = time.perf_counter()
    try:
        with opener.open(req, timeout=timeout_s) as resp:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            body = json.loads(resp.read().decode("utf-8"))
            return resp.status, body, elapsed_ms, None
    except urllib.error.HTTPError as exc:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            body = json.loads(raw)
        except Exception:
            body = {"raw": raw}
        return exc.code, body, elapsed_ms, None
    except Exception as exc:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        err_msg = str(exc)
        if bearer_token and bearer_token in err_msg:
            err_msg = err_msg.replace(bearer_token, "[REDACTED]")
        return 0, {}, elapsed_ms, err_msg


@dataclass(frozen=True)
class AuditSummary:
    acknowledged_submissions: int
    persisted_tickets: int
    lost_acknowledged_tickets: int
    duplicate_submissions: int
    duplicate_charges: int
    unexplained_attempts: int
    unfinished_tickets: int
    passed: bool
    status: str = "verified"  # "verified", "pending_host_a_verification", or "failed"


@dataclass(frozen=True)
class LevelResult:
    concurrency: int
    expected_tickets: int
    expected_requests: int
    total_requests: int
    wall_seconds: float
    throughput_req_s: float
    status_counts: dict[str, int]
    http_p50_ms: float | None
    http_p95_ms: float | None
    http_p99_ms: float | None
    db_lock_errors: int
    network_errors: int
    audit: AuditSummary
    passed_invariants: bool
    passed_latency_target: bool
    manifest_records: tuple[dict[str, Any], ...] = ()


@dataclass(frozen=True)
class RaceResult:
    name: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class StressReport:
    seed: int
    http_p95_target_ms: float
    smoke_passed: bool
    smoke_detail: str
    levels: tuple[LevelResult, ...]
    races: tuple[RaceResult, ...]
    highest_passing_concurrency: int
    remote_mode: bool = False
    manifest_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "http_p95_target_ms": self.http_p95_target_ms,
            "remote_mode": self.remote_mode,
            "manifest_path": self.manifest_path,
            "smoke_passed": self.smoke_passed,
            "smoke_detail": self.smoke_detail,
            "highest_passing_concurrency": self.highest_passing_concurrency,
            "levels": [
                {
                    "concurrency": lv.concurrency,
                    "expected_tickets": lv.expected_tickets,
                    "expected_requests": lv.expected_requests,
                    "total_requests": lv.total_requests,
                    "wall_seconds": round(lv.wall_seconds, 3),
                    "throughput_req_s": round(lv.throughput_req_s, 2),
                    "status_counts": lv.status_counts,
                    "http_p50_ms": lv.http_p50_ms,
                    "http_p95_ms": lv.http_p95_ms,
                    "http_p99_ms": lv.http_p99_ms,
                    "db_lock_errors": lv.db_lock_errors,
                    "network_errors": lv.network_errors,
                    "audit": lv.audit.__dict__,
                    "passed_invariants": lv.passed_invariants,
                    "passed_latency_target": lv.passed_latency_target,
                }
                for lv in self.levels
            ],
            "races": [r.__dict__ for r in self.races],
        }


def audit_sqlite_state(
    data_dir: Path,
    acknowledged_sub_to_tid: dict[str, str],
) -> AuditSummary:
    """Independently open SQLite DBs and verify every concurrency invariant."""
    app_conn = sqlite3.connect(str(data_dir / "support_app.db"))
    app_conn.row_factory = sqlite3.Row
    trace_conn = sqlite3.connect(str(data_dir / "traces.db"))
    trace_conn.row_factory = sqlite3.Row
    try:
        rows = app_conn.execute(
            "SELECT ticket_id, submission_id, confirmed_queue FROM support_tickets"
        ).fetchall()
        persisted_by_tid = {r["ticket_id"]: r for r in rows}
        persisted_subs = [r["submission_id"] for r in rows if r["submission_id"] is not None]
        dup_subs = len(persisted_subs) - len(set(persisted_subs))

        lost = sum(
            1
            for sub_id, tid in acknowledged_sub_to_tid.items()
            if tid not in persisted_by_tid or persisted_by_tid[tid]["submission_id"] != sub_id
        )
        unfinished = sum(1 for r in rows if r["confirmed_queue"] is None)

        # Check primary billing records per attempt (must be <= 1 per attempt, 0 duplicates)
        primary_usage = trace_conn.execute(
            "SELECT attempt_id, task_id, cost_usd, usage_completeness FROM usage WHERE is_primary_billing = 1"
        ).fetchall()
        attempt_counts = Counter(r["attempt_id"] for r in primary_usage)
        dup_charges = sum(c - 1 for c in attempt_counts.values() if c > 1)

        # Unexplained attempts: attempts in traces.db whose task_id is not in support_tickets
        unexplained = sum(1 for r in primary_usage if r["task_id"] not in persisted_by_tid)
        unbilled = sum(
            1 for r in primary_usage if r["usage_completeness"] != "complete" or r["cost_usd"] is None
        )
        unfinished += unbilled

        passed = (
            lost == 0
            and dup_subs == 0
            and dup_charges == 0
            and unexplained == 0
        )
        return AuditSummary(
            acknowledged_submissions=len(acknowledged_sub_to_tid),
            persisted_tickets=len(rows),
            lost_acknowledged_tickets=lost,
            duplicate_submissions=dup_subs,
            duplicate_charges=dup_charges,
            unexplained_attempts=unexplained,
            unfinished_tickets=unfinished,
            passed=passed,
        )
    finally:
        app_conn.close()
        trace_conn.close()


def _run_smoke_test(root_dir: Path) -> tuple[bool, str]:
    smoke_dir = root_dir / "smoke"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    # Phase 1: submit, review, reconcile, stop server
    srv, backend = create_review_server(smoke_dir, host="127.0.0.1", port=0)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{port}"
    try:
        st1, created, _, err1 = _http_json(
            opener,
            "POST",
            f"{base}/api/tickets",
            {"text": "Double charged on invoice #101", "submission_id": "smoke_sub_1"},
        )
        if err1 or st1 != 201:
            return False, f"Submit failed: status={st1} err={err1}"
        tid = created["ticket_id"]

        st2, rev, _, err2 = _http_json(
            opener,
            "POST",
            f"{base}/api/tickets/{tid}/review",
            {"confirmed_queue": "billing"},
        )
        if err2 or st2 != 200 or not rev.get("matched"):
            return False, f"Review failed: status={st2} err={err2}"

        st3, rec, _, err3 = _http_json(opener, "POST", f"{base}/api/tickets/{tid}/reconcile", {})
        if err3 or st3 != 200 or rec.get("billing_status") != "reconciled":
            return False, f"Reconcile failed: status={st3} err={err3}"
        expected_cost = rec["simulated_total_cost_usd"]
    finally:
        srv.shutdown()
        srv.server_close()
        backend.close()
        t.join(timeout=2.0)

    # Phase 2: restart server on same directory and verify durable receipt
    srv2, backend2 = create_review_server(smoke_dir, host="127.0.0.1", port=0)
    port2 = srv2.server_address[1]
    t2 = threading.Thread(target=srv2.serve_forever, daemon=True)
    t2.start()
    try:
        st4, fetched, _, err4 = _http_json(opener, "GET", f"http://127.0.0.1:{port2}/api/tickets/{tid}")
        ok = (
            err4 is None
            and st4 == 200
            and fetched["ticket_id"] == tid
            and fetched["submission_id"] == "smoke_sub_1"
            and fetched["matched"] is True
            and fetched["simulated_total_cost_usd"] == expected_cost
            and len(fetched["attempts"]) == 1
        )
        return ok, f"ticket_id={tid} cost=${expected_cost:.6f} persisted_after_restart={ok}"
    finally:
        srv2.shutdown()
        srv2.server_close()
        backend2.close()
        t2.join(timeout=2.0)


def _run_independent_level(
    *,
    root_dir: Path,
    concurrency: int,
    tickets_per_client: int,
    seed: int,
    max_runtime_s: float,
    http_p95_target_ms: float,
    remote_base_url: str | None = None,
    submitter_token: str | None = None,
    reviewer_token: str | None = None,
    ca_file: str | Path | None = None,
) -> LevelResult:
    level_dir = root_dir / f"level_c{concurrency}"
    srv = None
    backend = None
    srv_thread = None
    if remote_base_url is None:
        srv, backend = create_review_server(level_dir, host="127.0.0.1", port=0, max_in_flight=max(32, concurrency * 2))
        port = srv.server_address[1]
        srv_thread = threading.Thread(target=srv.serve_forever, daemon=True)
        srv_thread.start()
        base_url = f"http://127.0.0.1:{port}"
    else:
        base_url = remote_base_url.rstrip("/")

    latencies_ms: list[float] = []
    status_counts: Counter[str] = Counter()
    db_lock_errors = 0
    network_errors = 0
    acked_subs: dict[str, str] = {}
    manifest_records: list[dict[str, Any]] = []
    stats_lock = threading.Lock()
    deadline = time.perf_counter() + max_runtime_s
    t_start = time.perf_counter()
    expected_tickets = concurrency * tickets_per_client
    expected_requests = expected_tickets * 3

    def _client_worker(worker_id: int) -> None:
        nonlocal db_lock_errors, network_errors
        opener = _build_opener(ca_file)
        rng = random.Random(seed * 1000 + concurrency * 100 + worker_id)
        for i in range(tickets_per_client):
            if time.perf_counter() >= deadline:
                break
            tpl, queue = _MESSAGES[(worker_id + i) % len(_MESSAGES)]
            sub_id = f"s{seed}_c{concurrency}_w{worker_id}_t{i}"
            msg = tpl.format(n=rng.randint(1000, 9999))

            st, body, ms, err = _http_json(
                opener,
                "POST",
                f"{base_url}/api/tickets",
                {"text": msg, "submission_id": sub_id},
                bearer_token=submitter_token,
            )
            with stats_lock:
                latencies_ms.append(ms)
                if err:
                    network_errors += 1
                    status_counts["net_err"] += 1
                else:
                    status_counts[str(st)] += 1
                    if "locked" in str(body.get("error", "")).lower():
                        db_lock_errors += 1
            if err or st not in (200, 201):
                continue
            tid = body["ticket_id"]
            rec_entry: dict[str, Any] = {
                "level": concurrency,
                "submission_id": sub_id,
                "ticket_id": tid,
                "submit_status": st,
                "expected_confirmed_queue": queue,
                "review_status": None,
                "reconcile_status": None,
                "reconciled_cost_usd": None,
            }
            with stats_lock:
                acked_subs[sub_id] = tid

            # Alternate review/reconcile order across tickets
            steps = ["review", "reconcile"] if (i % 2 == 0) else ["reconcile", "review"]
            for step in steps:
                if step == "review":
                    st2, b2, ms2, e2 = _http_json(
                        opener,
                        "POST",
                        f"{base_url}/api/tickets/{tid}/review",
                        {"confirmed_queue": queue},
                        bearer_token=reviewer_token,
                    )
                    if not e2:
                        rec_entry["review_status"] = st2
                else:
                    st2, b2, ms2, e2 = _http_json(
                        opener,
                        "POST",
                        f"{base_url}/api/tickets/{tid}/reconcile",
                        {},
                        bearer_token=reviewer_token,
                    )
                    if not e2:
                        rec_entry["reconcile_status"] = st2
                        rec_entry["reconciled_cost_usd"] = b2.get("simulated_total_cost_usd")
                with stats_lock:
                    latencies_ms.append(ms2)
                    if e2:
                        network_errors += 1
                        status_counts["net_err"] += 1
                    else:
                        status_counts[str(st2)] += 1
                        if "locked" in str(b2.get("error", "")).lower():
                            db_lock_errors += 1
            with stats_lock:
                manifest_records.append(rec_entry)

    try:
        threads = [threading.Thread(target=_client_worker, args=(w,)) for w in range(concurrency)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        wall_s = max(0.001, time.perf_counter() - t_start)
    finally:
        if srv is not None and backend is not None and srv_thread is not None:
            srv.shutdown()
            srv.server_close()
            backend.close()
            srv_thread.join(timeout=2.0)

    dist = compute_distribution(latencies_ms)
    completed_all_expected = (
        len(acked_subs) == expected_tickets and len(latencies_ms) == expected_requests
    )
    if remote_base_url is None:
        audit = audit_sqlite_state(level_dir, acked_subs)
        passed_inv = (
            audit.passed
            and completed_all_expected
            and db_lock_errors == 0
            and network_errors == 0
            and status_counts.get("500", 0) == 0
        )
    else:
        # Remote mode CANNOT verify server SQLite directly; mark pending Host A audit!
        audit = AuditSummary(
            acknowledged_submissions=len(acked_subs),
            persisted_tickets=0,
            lost_acknowledged_tickets=0,
            duplicate_submissions=0,
            duplicate_charges=0,
            unexplained_attempts=0,
            unfinished_tickets=max(0, expected_tickets - len(acked_subs)),
            passed=False,
            status="pending_host_a_verification",
        )
        passed_inv = False

    passed_lat = dist.p95 is not None and dist.p95 <= http_p95_target_ms
    return LevelResult(
        concurrency=concurrency,
        expected_tickets=expected_tickets,
        expected_requests=expected_requests,
        total_requests=len(latencies_ms),
        wall_seconds=wall_s,
        throughput_req_s=len(latencies_ms) / wall_s,
        status_counts=dict(sorted(status_counts.items())),
        http_p50_ms=dist.p50,
        http_p95_ms=dist.p95,
        http_p99_ms=dist.p99,
        db_lock_errors=db_lock_errors,
        network_errors=network_errors,
        audit=audit,
        passed_invariants=passed_inv,
        passed_latency_target=passed_lat,
        manifest_records=tuple(manifest_records),
    )


def _run_contention_races(root_dir: Path) -> tuple[RaceResult, ...]:
    race_dir = root_dir / "races"
    srv, backend = create_review_server(race_dir, host="127.0.0.1", port=0, max_in_flight=32)
    port = srv.server_address[1]
    srv_thread = threading.Thread(target=srv.serve_forever, daemon=True)
    srv_thread.start()
    base = f"http://127.0.0.1:{port}"
    results: list[RaceResult] = []

    try:
        # Race 1: Duplicate submission at the same instant via Barrier(2)
        b1 = threading.Barrier(2)
        r1_out: list[tuple[int, dict[str, Any]]] = []
        r1_lock = threading.Lock()

        def _dup_sub() -> None:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            b1.wait()
            st, body, _, _ = _http_json(
                opener,
                "POST",
                f"{base}/api/tickets",
                {"text": "Double charge on invoice #777", "submission_id": "race_sub_1"},
            )
            with r1_lock:
                r1_out.append((st, body))

        ts = [threading.Thread(target=_dup_sub) for _ in range(2)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()

        tids = {b.get("ticket_id") for _, b in r1_out}
        statuses = sorted(st for st, _ in r1_out)
        attempts = len(r1_out[0][1].get("attempts", [])) if r1_out else 0
        ok1 = len(tids) == 1 and statuses == [200, 201] and attempts == 1
        shared_tid = next(iter(tids))
        results.append(
            RaceResult(
                name="duplicate_submission_barrier",
                passed=ok1,
                detail=f"statuses={statuses} unique_tickets={len(tids)} attempts={attempts}",
            )
        )

        # Race 2: Two reviewers submit different queues for the same ticket at the same instant
        b2 = threading.Barrier(2)
        r2_out: list[tuple[int, dict[str, Any]]] = []
        r2_lock = threading.Lock()

        def _review_race(q: str) -> None:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            b2.wait()
            st, body, _, _ = _http_json(
                opener,
                "POST",
                f"{base}/api/tickets/{shared_tid}/review",
                {"confirmed_queue": q},
            )
            with r2_lock:
                r2_out.append((st, body))

        t_a = threading.Thread(target=_review_race, args=("billing",))
        t_b = threading.Thread(target=_review_race, args=("shipping",))
        t_a.start()
        t_b.start()
        t_a.join()
        t_b.join()

        rev_statuses = sorted(st for st, _ in r2_out)
        conflict_body = next((b for st, b in r2_out if st == 409), {})
        saved_rec = conflict_body.get("saved_receipt", {})
        ok2 = (
            rev_statuses == [200, 409]
            and saved_rec.get("predicted_queue") == "billing"
            and saved_rec.get("confirmed_queue") in ("billing", "shipping")
        )
        results.append(
            RaceResult(
                name="conflicting_review_barrier",
                passed=ok2,
                detail=f"statuses={rev_statuses} saved_confirmed={saved_rec.get('confirmed_queue')} orig_pred={saved_rec.get('predicted_queue')}",
            )
        )

        # Race 3: Two clients reconcile the same bill simultaneously
        b3 = threading.Barrier(2)
        r3_out: list[tuple[int, dict[str, Any]]] = []
        r3_lock = threading.Lock()

        def _reconcile_race() -> None:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            b3.wait()
            st, body, _, _ = _http_json(
                opener,
                "POST",
                f"{base}/api/tickets/{shared_tid}/reconcile",
                {},
            )
            with r3_lock:
                r3_out.append((st, body))

        ts3 = [threading.Thread(target=_reconcile_race) for _ in range(2)]
        for t in ts3:
            t.start()
        for t in ts3:
            t.join()

        rec_statuses = sorted(st for st, _ in r3_out)
        costs = {b.get("simulated_total_cost_usd") for _, b in r3_out}
        att_counts = {len(b.get("attempts", [])) for _, b in r3_out}
        ok3 = rec_statuses == [200, 200] and len(costs) == 1 and att_counts == {1}
        results.append(
            RaceResult(
                name="simultaneous_reconcile_barrier",
                passed=ok3,
                detail=f"statuses={rec_statuses} unique_cost={costs} attempts={att_counts}",
            )
        )

        # Race 4: Client sends POST over raw socket, drops connection WITHOUT reading response,
        # then retries using ONLY its original submission_id (true unknown-outcome recovery).
        lost_payload = json.dumps(
            {"text": "Need refund for invoice #888", "submission_id": "lost_resp_sub_1"}
        ).encode("utf-8")
        raw_req = (
            b"POST /api/tickets HTTP/1.1\r\n"
            + f"Host: 127.0.0.1:{port}\r\n".encode("ascii")
            + b"Content-Type: application/json\r\n"
            + f"Content-Length: {len(lost_payload)}\r\n".encode("ascii")
            + b"Connection: close\r\n\r\n"
            + lost_payload
        )
        with socket.create_connection(("127.0.0.1", port), timeout=2.0) as sock:
            sock.sendall(raw_req)
            # Client disconnects immediately without reading any response bytes
        time.sleep(0.05)  # allow server to finish processing the orphaned request

        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        st_retry, retry_b, _, err_retry = _http_json(
            opener,
            "POST",
            f"{base}/api/tickets",
            {"text": "Need refund for invoice #888", "submission_id": "lost_resp_sub_1"},
        )
        ok4 = (
            err_retry is None
            and st_retry in (200, 201)
            and retry_b.get("submission_id") == "lost_resp_sub_1"
            and len(retry_b.get("attempts", [])) == 1
        )
        results.append(
            RaceResult(
                name="lost_response_retry_idempotency",
                passed=ok4,
                detail=f"first=client_disconnected_unread retry={st_retry} ticket={retry_b.get('ticket_id')} attempts={len(retry_b.get('attempts', []))}",
            )
        )
    finally:
        srv.shutdown()
        srv.server_close()
        backend.close()
        srv_thread.join(timeout=2.0)

    # Race 5: Capacity saturation -> retryable 503 within timeout
    cap_dir = root_dir / "capacity"
    cap_srv, cap_backend = create_review_server(
        cap_dir, host="127.0.0.1", port=0, max_in_flight=1, capacity_timeout_s=0.0
    )
    cap_port = cap_srv.server_address[1]
    cap_thread = threading.Thread(target=cap_srv.serve_forever, daemon=True)
    cap_thread.start()
    cap_base = f"http://127.0.0.1:{cap_port}"
    try:
        # Hold the single capacity slot so an incoming HTTP request immediately gets 503
        acquired = cap_backend._capacity_sem.acquire(blocking=False)
        try:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            st_cap, body_cap, _, _ = _http_json(
                opener,
                "POST",
                f"{cap_base}/api/tickets",
                {"text": "Overflow test", "submission_id": "cap_sub_1"},
            )
            ok5 = st_cap == 503 and body_cap.get("retryable") is True
            results.append(
                RaceResult(
                    name="capacity_saturation_503",
                    passed=ok5,
                    detail=f"status={st_cap} retryable={body_cap.get('retryable')}",
                )
            )
        finally:
            if acquired:
                cap_backend._capacity_sem.release()
    finally:
        cap_srv.shutdown()
        cap_srv.server_close()
        cap_backend.close()
        cap_thread.join(timeout=2.0)

    return tuple(results)


def run_stress_suite(
    *,
    levels: tuple[int, ...] = (1, 5, 20),
    tickets_per_client: int = 8,
    seed: int = 42,
    max_runtime_s: float = 30.0,
    http_p95_target_ms: float = 250.0,
    remote_base_url: str | None = None,
    manifest_out: str | Path | None = None,
    submitter_token: str | None = None,
    reviewer_token: str | None = None,
    ca_file: str | Path | None = None,
) -> StressReport:
    """Execute smoke test, independent concurrency levels, barrier races, and SQLite audit."""
    resolved_sub = submitter_token if submitter_token is not None else (os.environ.get("LLM_OPT_SUBMITTER_TOKEN") or None)
    resolved_rev = reviewer_token if reviewer_token is not None else (os.environ.get("LLM_OPT_REVIEWER_TOKEN") or None)
    with tempfile.TemporaryDirectory(prefix="llm_opt_stress_") as tmp:
        root = Path(tmp)
        smoke_ok, smoke_detail = (
            _run_smoke_test(root)
            if remote_base_url is None
            else (True, "skipped (remote mode — verify restart durability on Host A)")
        )

        level_results: list[LevelResult] = []
        all_manifest_records: list[dict[str, Any]] = []
        for conc in levels:
            lv = _run_independent_level(
                root_dir=root,
                concurrency=conc,
                tickets_per_client=tickets_per_client,
                seed=seed,
                max_runtime_s=max_runtime_s,
                http_p95_target_ms=http_p95_target_ms,
                remote_base_url=remote_base_url,
                submitter_token=resolved_sub,
                reviewer_token=resolved_rev,
                ca_file=ca_file,
            )
            level_results.append(lv)
            all_manifest_records.extend(lv.manifest_records)

        race_results = _run_contention_races(root) if remote_base_url is None else ()

        written_manifest: str | None = None
        if manifest_out is not None:
            mpath = Path(manifest_out)
            mpath.parent.mkdir(parents=True, exist_ok=True)
            manifest_payload = {
                "seed": seed,
                "remote_base_url": remote_base_url,
                "levels": list(levels),
                "tickets_per_client": tickets_per_client,
                "expected_total_tickets": sum(lv.expected_tickets for lv in level_results),
                "expected_total_requests": sum(lv.expected_requests for lv in level_results),
                "observed_total_requests": sum(lv.total_requests for lv in level_results),
                "network_errors": sum(lv.network_errors for lv in level_results),
                "records": all_manifest_records,
            }
            mpath.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")
            written_manifest = str(mpath)

        highest = 0
        for lv in level_results:
            if lv.passed_invariants and lv.passed_latency_target:
                highest = max(highest, lv.concurrency)

        return StressReport(
            seed=seed,
            http_p95_target_ms=http_p95_target_ms,
            smoke_passed=smoke_ok,
            smoke_detail=smoke_detail,
            levels=tuple(level_results),
            races=race_results,
            highest_passing_concurrency=highest,
            remote_mode=(remote_base_url is not None),
            manifest_path=written_manifest,
        )


def audit_remote_manifest(data_dir: str | Path, manifest_path: str | Path) -> dict[str, Any]:
    """Run on Host A to independently verify a Host B stress-test manifest against SQLite DBs."""
    ddir = Path(data_dir)
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    records: list[dict[str, Any]] = manifest["records"]
    expected_tickets = int(manifest["expected_total_tickets"])
    expected_requests = int(manifest["expected_total_requests"])
    observed_requests = int(manifest["observed_total_requests"])
    client_net_errors = int(manifest.get("network_errors", 0))

    app_conn = sqlite3.connect(str(ddir / "support_app.db"))
    app_conn.row_factory = sqlite3.Row
    trace_conn = sqlite3.connect(str(ddir / "traces.db"))
    trace_conn.row_factory = sqlite3.Row
    try:
        tickets = {
            r["ticket_id"]: r
            for r in app_conn.execute(
                "SELECT ticket_id, submission_id, predicted_queue, confirmed_queue FROM support_tickets"
            ).fetchall()
        }
        bills = app_conn.execute(
            "SELECT provider_request_id, ticket_id, reconciled FROM simulated_billing_ledger"
        ).fetchall()
        primary_usage = trace_conn.execute(
            "SELECT attempt_id, task_id, cost_usd, usage_completeness FROM usage WHERE is_primary_billing = 1"
        ).fetchall()
        outcomes_by_tid = {
            r["task_id"]: r
            for r in trace_conn.execute("SELECT task_id, success FROM outcomes").fetchall()
        }

        missing_or_mismatched_tickets = 0
        mismatched_reviews = 0
        missing_optimizer_outcomes = 0
        manifest_tids: set[str] = set()

        for rec in records:
            tid = rec["ticket_id"]
            sub_id = rec["submission_id"]
            manifest_tids.add(tid)
            row = tickets.get(tid)
            if row is None or row["submission_id"] != sub_id:
                missing_or_mismatched_tickets += 1
                continue
            if row["confirmed_queue"] != rec["expected_confirmed_queue"]:
                mismatched_reviews += 1
            if tid not in outcomes_by_tid:
                missing_optimizer_outcomes += 1

        # Verify every provider bill/dispatch is accounted for and reconciled exactly once
        unexplained_provider_bills = sum(
            1 for b in bills if b["ticket_id"] not in manifest_tids or b["ticket_id"] not in tickets
        )
        unreconciled_provider_bills = sum(1 for b in bills if b["reconciled"] != 1)

        attempt_counts = Counter(u["attempt_id"] for u in primary_usage)
        duplicate_charges = sum(c - 1 for c in attempt_counts.values() if c > 1)
        incomplete_usage = sum(
            1 for u in primary_usage if u["usage_completeness"] != "complete" or u["cost_usd"] is None
        )

        passed = (
            len(records) == expected_tickets
            and observed_requests == expected_requests
            and client_net_errors == 0
            and len(tickets) == expected_tickets
            and missing_or_mismatched_tickets == 0
            and mismatched_reviews == 0
            and missing_optimizer_outcomes == 0
            and len(bills) == expected_tickets
            and unexplained_provider_bills == 0
            and unreconciled_provider_bills == 0
            and duplicate_charges == 0
            and incomplete_usage == 0
        )
        return {
            "passed": passed,
            "expected_tickets": expected_tickets,
            "manifest_tickets": len(records),
            "expected_requests": expected_requests,
            "observed_requests": observed_requests,
            "client_network_errors": client_net_errors,
            "persisted_tickets": len(tickets),
            "provider_bills_total": len(bills),
            "missing_or_mismatched_tickets": missing_or_mismatched_tickets,
            "mismatched_reviews": mismatched_reviews,
            "missing_optimizer_outcomes": missing_optimizer_outcomes,
            "unexplained_provider_bills": unexplained_provider_bills,
            "unreconciled_provider_bills": unreconciled_provider_bills,
            "duplicate_charges": duplicate_charges,
            "incomplete_usage": incomplete_usage,
        }
    finally:
        app_conn.close()
        trace_conn.close()


def format_stress_report(report: StressReport) -> str:
    """Render a concise one-page stress-test results table."""
    lines: list[str] = []
    lines.append(f"=== Ticket Review App Stress Test (seed={report.seed}, HTTP p95 target <= {report.http_p95_target_ms:.0f}ms) ===")
    lines.append(f"Smoke test (restart durability): {'PASS' if report.smoke_passed else 'FAIL'} — {report.smoke_detail}")
    lines.append("")
    lines.append("Independent Concurrent Traffic (real HTTP elapsed time, separate from simulated model latency):")
    lines.append(
        f"{'Clients':>7} | {'Reqs':>9} | {'Req/s':>7} | {'p50 ms':>7} | {'p95 ms':>7} | {'p99 ms':>7} | "
        f"{'Locks':>5} | {'Lost':>4} | {'DupBill':>7} | {'Result':<14}"
    )
    lines.append("-" * 100)
    for lv in report.levels:
        p99_str = f"{lv.http_p99_ms:.1f}" if lv.http_p99_ms is not None else "n/a"
        if lv.audit.status == "pending_host_a_verification":
            res_str = "PENDING_AUDIT" if (lv.passed_latency_target and lv.network_errors == 0 and lv.total_requests == lv.expected_requests) else "FAIL"
        else:
            res_str = "PASS" if (lv.passed_invariants and lv.passed_latency_target) else "FAIL"
        lines.append(
            f"{lv.concurrency:>7} | {lv.total_requests:>4}/{lv.expected_requests:<4} | {lv.throughput_req_s:>7.1f} | "
            f"{(lv.http_p50_ms or 0):>7.1f} | {(lv.http_p95_ms or 0):>7.1f} | {p99_str:>7} | "
            f"{lv.db_lock_errors:>5} | {lv.audit.lost_acknowledged_tickets:>4} | "
            f"{lv.audit.duplicate_charges:>7} | {res_str:<14}"
        )
    if report.races:
        lines.append("")
        lines.append("Contention Races (synchronized barriers):")
        for r in report.races:
            lines.append(f"  - [{'PASS' if r.passed else 'FAIL'}] {r.name}: {r.detail}")
    lines.append("")
    if report.remote_mode:
        lines.append("Remote DB audit status: PENDING_HOST_A_VERIFICATION")
        if report.manifest_path:
            lines.append(f"Manifest exported: {report.manifest_path}")
            lines.append("Run on Host A: python -m llm_optimizer audit-manifest --data-dir <dir> --manifest <path>")
        else:
            lines.append("Tip: pass --manifest-out <path> to export an auditable manifest for Host A.")
    else:
        lines.append(
            f"Highest concurrency meeting all invariants + HTTP p95 <= {report.http_p95_target_ms:.0f}ms: "
            f"{report.highest_passing_concurrency} concurrent clients"
        )
    return "\n".join(lines)

"""Persistent local ticket-review web app around TicketClassifierV1Workflow.

Separates application data (customer message, review state, simulated provider
billing ledger) in support_app.db from optimizer telemetry (traces.db, registry.db),
joining records solely by opaque ticket_id.
"""

from __future__ import annotations

import json
import logging
import os
import queue
import sqlite3
import threading
import time
import urllib.parse
from contextlib import contextmanager
from dataclasses import replace
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable
from uuid import uuid4

from llm_optimizer.adapters.base import AdapterRequest, AdapterResponse, ProviderError
from llm_optimizer.adapters.mock import MockProviderAdapter
from llm_optimizer.auth import AuthConfig, ROLE_REVIEWER, ROLE_SUBMITTER, is_loopback_host
from llm_optimizer.backup import create_backup, prune_backups
from llm_optimizer.models import FeaturePolicy, UsageCompleteness
from llm_optimizer.observability import MetricsRegistry, emit_request_log
from llm_optimizer.pilot import _mock_ticket_classifier_response, build_ticket_prompt_builder
from llm_optimizer.real_provider import (
    DailySpendTracker,
    LedgerRecordingProviderAdapter,
    ProviderConfig,
    build_real_adapter,
    utc_day_str,
)
from llm_optimizer.registry import PolicyRegistry
from llm_optimizer.store import TraceStore
from llm_optimizer.v1 import TicketClassifierV1Workflow

VALID_QUEUES = ("billing", "technical", "account", "shipping")
_LOGGER = logging.getLogger(__name__)


def _parse_outbox_max_attempts(override: int | None = None) -> int:
    if override is not None:
        return max(1, int(override))
    raw = (os.environ.get("LLM_OPT_OUTBOX_MAX_ATTEMPTS") or "10").strip()
    try:
        return max(1, int(raw))
    except ValueError:
        return 10


def read_outbox_stats(data_dir: str | Path) -> dict[str, int]:
    """Return {'pending': n, 'dead': n} from support_app.db in data_dir."""
    db_path = Path(data_dir) / "support_app.db"
    conn = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True, timeout=10.0)
    try:
        cols = {row[1] for row in conn.execute("PRAGMA table_info(review_outbox)").fetchall()}
        if "dead" in cols:
            pending = conn.execute(
                "SELECT COUNT(*) FROM review_outbox WHERE delivered = 0 AND dead = 0"
            ).fetchone()[0]
            dead = conn.execute(
                "SELECT COUNT(*) FROM review_outbox WHERE delivered = 0 AND dead = 1"
            ).fetchone()[0]
        else:
            pending = conn.execute(
                "SELECT COUNT(*) FROM review_outbox WHERE delivered = 0"
            ).fetchone()[0]
            dead = 0
        return {"pending": int(pending), "dead": int(dead)}
    finally:
        conn.close()


def requeue_outbox_event_db(data_dir: str | Path, event_id: str) -> bool:
    """Reset dead=0, attempts=0 for one exact event_id in support_app.db."""
    db_path = Path(data_dir) / "support_app.db"
    conn = sqlite3.connect(str(db_path), timeout=10.0)
    try:
        conn.execute("PRAGMA busy_timeout=10000;")
        cur = conn.execute(
            "UPDATE review_outbox SET dead = 0, attempts = 0 WHERE event_id = ?",
            (event_id,),
        )
        conn.commit()
        return cur.rowcount > 0
    finally:
        conn.close()


class ReviewConflictError(Exception):
    """Raised when a review collides with an already-saved review or stale version."""

    def __init__(self, message: str, saved_receipt: dict[str, Any]) -> None:
        super().__init__(message)
        self.saved_receipt = saved_receipt


class CapacityExceededError(Exception):
    """Raised when the server reaches its configured in-flight concurrency limit."""


class PayloadTooLargeError(Exception):
    """Raised when an HTTP request body exceeds the configured size limit."""


class _RequestTiming:
    """Per-request phase timer for Server-Timing diagnostics."""

    __slots__ = ("start_s", "lock_wait_ms", "flush_ms", "commit_ms")

    def __init__(self) -> None:
        self.start_s = time.perf_counter()
        self.lock_wait_ms = 0.0
        self.flush_ms = 0.0
        self.commit_ms = 0.0

    def header_value(self) -> str:
        total_ms = (time.perf_counter() - self.start_s) * 1000.0
        return (
            f"lock_wait;dur={self.lock_wait_ms:.2f}, "
            f"flush;dur={self.flush_ms:.2f}, "
            f"commit;dur={self.commit_ms:.2f}, "
            f"total;dur={total_ms:.2f}"
        )


def _maybe_crash(point_name: str) -> None:
    """Test-only hard-crash hook triggered only when LLM_OPT_CRASH_POINT matches."""
    if os.environ.get("LLM_OPT_CRASH_POINT") == point_name:
        os._exit(99)


class _PersistentDummyBillingProvider(MockProviderAdapter):
    """Mock provider that withholds inline usage and persists bills in support_app.db."""

    def __init__(self, record_bill_fn) -> None:
        super().__init__(
            response_fn=_mock_ticket_classifier_response,
            simulate_timing_without_sleep=True,
        )
        self._record_bill_fn = record_bill_fn

    def invoke(self, request: AdapterRequest, *, timeout_s: float) -> AdapterResponse:
        response = super().invoke(request, timeout_s=timeout_s)
        if response.provider_request_id is None or response.raw_usage is None:
            raise RuntimeError("Simulated provider did not produce a billing record")
        predicted_q: str | None = None
        try:
            predicted_q = json.loads(response.output_text).get("queue")
        except Exception:
            predicted_q = None
        # Extract opaque ticket_id from prompt user/system metadata if present via active context
        self._record_bill_fn(
            provider_request_id=response.provider_request_id,
            provider=self.name,
            model=request.model,
            raw_usage=response.raw_usage,
            predicted_queue=predicted_q,
            simulated_duration_ms=response.simulated_total_ms,
        )
        # Withhold inline usage so billing stays 'pending' until reconciliation arrives
        return replace(response, raw_usage=None)


class TicketReviewBackend:
    """Persistent SQLite backend for submitting, reviewing, reconciling, and inspecting tickets."""

    def __init__(
        self,
        data_dir: str | Path,
        *,
        max_in_flight: int = 32,
        capacity_timeout_s: float = 0.5,
        outbox_retry_interval_s: float = 5.0,
        outbox_retry_min_age_s: float = 5.0,
        outbox_max_attempts: int | None = None,
        provider_config: ProviderConfig | None = None,
        backup_dir: str | Path | None = None,
        backup_interval_s: float = 3600.0,
        backup_keep: int = 14,
    ) -> None:
        self._provider_config = ProviderConfig.from_env() if provider_config is None else provider_config
        self.provider_name = self._provider_config.provider
        self._outbox_max_attempts = _parse_outbox_max_attempts(outbox_max_attempts)
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._submission_locks: dict[str, threading.Lock] = {}
        self._submission_locks_guard = threading.Lock()
        self._ticket_locks: dict[str, threading.Lock] = {}
        self._ticket_locks_guard = threading.Lock()
        self._capacity_sem = threading.BoundedSemaphore(max(1, max_in_flight))
        self._capacity_timeout_s = max(0.0, capacity_timeout_s)
        self._in_flight_cond = threading.Condition()
        self._in_flight_count = 0
        self._active_dispatch = threading.local()
        self._timing_local = threading.local()

        # Support app database (holds customer text, review state, outbox, and simulated billing feed)
        self._app_db_path = self.data_dir / "support_app.db"
        self._app_conn = sqlite3.connect(str(self._app_db_path), timeout=10.0, check_same_thread=False)
        self._app_conn.row_factory = sqlite3.Row
        self._init_app_schema()
        self._app_conn.isolation_level = None
        # Group-commit writer for support_app.db (keeps synchronous=FULL while amortizing fsync across concurrent writers)
        self._write_queue: queue.Queue[tuple[Callable[[sqlite3.Connection], Any], threading.Event, list[Any]] | None] = queue.Queue()
        self._write_stop = threading.Event()
        self._write_thread = threading.Thread(
            target=self._app_write_loop,
            name="support-db-group-commit",
            daemon=True,
        )
        self._write_thread.start()
        # Separate read-only WAL connection so receipt/list reads do not contend with the writer lock
        self._read_lock = threading.RLock()
        self._app_read_conn = sqlite3.connect(
            f"{self._app_db_path.resolve().as_uri()}?mode=ro",
            uri=True,
            timeout=10.0,
            check_same_thread=False,
        )
        self._app_read_conn.row_factory = sqlite3.Row
        self._app_read_conn.execute("PRAGMA busy_timeout=10000;")

        # Optimizer databases (joined ONLY by opaque ticket_id; no customer text stored)
        self.store = TraceStore(self.data_dir / "traces.db")
        self.registry = PolicyRegistry(self.data_dir / "registry.db")
        self.price_book = self._provider_config.build_price_book()
        self.feature_id = "ticket_classifier"
        if self._provider_config.provider == "mock":
            self.default_policy = FeaturePolicy(
                feature_id=self.feature_id,
                policy_version="v1_baseline_gpt4o",
                provider="mock",
                model="gpt-4o",
                prompt_version="ticket_v1_dynamic_prefix",
                max_output_tokens=64,
                description="Initial baseline policy (simulated mock provider).",
            )
            self._spend_tracker: DailySpendTracker | None = None
            self._provider: Any = _PersistentDummyBillingProvider(self._save_pending_bill)
            adapters: dict[str, Any] = {"mock": self._provider}
        else:
            prov = self._provider_config.provider
            mdl = self._provider_config.model
            self.default_policy = FeaturePolicy(
                feature_id=self.feature_id,
                policy_version=f"v1_{prov}_{mdl}",
                provider=prov,
                model=mdl,
                prompt_version="ticket_v1_dynamic_prefix",
                max_output_tokens=64,
                description=f"Configured {prov} policy ({mdl}).",
            )
            assert self._provider_config.daily_spend_cap_usd is not None
            self._spend_tracker = DailySpendTracker(
                daily_cap_usd=self._provider_config.daily_spend_cap_usd,
                get_spent_today_fn=self._get_spent_today,
            )
            self._provider = LedgerRecordingProviderAdapter(
                inner=build_real_adapter(self._provider_config),
                record_bill_fn=self._save_pending_bill,
                spend_tracker=self._spend_tracker,
                price_book=self.price_book,
            )
            adapters = {prov: self._provider}

        try:
            self.registry.get_active_policy(self.feature_id)
        except KeyError:
            self.registry.register_policy(self.default_policy, activate=True)

        self.workflow = TicketClassifierV1Workflow(
            feature_id=self.feature_id,
            registry=self.registry,
            store=self.store,
            prompt_builder=build_ticket_prompt_builder(),
            adapters=adapters,
            default_policy=self.default_policy,
            price_book=self.price_book,
        )
        # Deliver any pending review outbox events left behind by an earlier crash
        if os.environ.get("LLM_OPT_SKIP_STARTUP_OUTBOX_DRAIN") != "1":
            self.drain_review_outbox()

        # Background retry: re-deliver review outcomes whose inline delivery failed transiently.
        self._outbox_retry_interval_s = max(0.01, outbox_retry_interval_s)
        self._outbox_retry_min_age_s = max(0.0, outbox_retry_min_age_s)
        self._outbox_stop = threading.Event()
        self._outbox_thread = threading.Thread(
            target=self._outbox_retry_loop, name="review-outbox-retry", daemon=True
        )
        self._outbox_thread.start()

        # Optional scheduled online backup thread (off when backup_dir is None).
        self._backup_dir = Path(backup_dir) if backup_dir is not None else None
        self._backup_interval_s = max(0.05, float(backup_interval_s))
        self._backup_keep = max(1, int(backup_keep))
        self._backup_stop = threading.Event()
        self._backup_thread: threading.Thread | None = None
        if self._backup_dir is not None:
            self._backup_thread = threading.Thread(
                target=self._scheduled_backup_loop, name="review-scheduled-backup", daemon=True
            )
            self._backup_thread.start()

    def _scheduled_backup_loop(self) -> None:
        assert self._backup_dir is not None
        while not self._backup_stop.wait(self._backup_interval_s):
            try:
                create_backup(self.data_dir, self._backup_dir)
                prune_backups(self._backup_dir, keep=self._backup_keep)
            except Exception as exc:
                _LOGGER.error("Scheduled backup failed: %s", type(exc).__name__)

    def enter_in_flight(self) -> None:
        with self._in_flight_cond:
            self._in_flight_count += 1

    def exit_in_flight(self) -> None:
        with self._in_flight_cond:
            self._in_flight_count = max(0, self._in_flight_count - 1)
            if self._in_flight_count == 0:
                self._in_flight_cond.notify_all()

    def wait_for_in_flight(self, timeout_s: float = 10.0) -> bool:
        deadline = time.monotonic() + max(0.0, timeout_s)
        with self._in_flight_cond:
            while self._in_flight_count > 0:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._in_flight_cond.wait(timeout=remaining)
            return True

    def _outbox_retry_loop(self) -> None:
        while not self._outbox_stop.wait(self._outbox_retry_interval_s):
            try:
                self.drain_review_outbox(min_age_s=self._outbox_retry_min_age_s)
            except Exception:
                # Leave the row undelivered; the next tick retries it.
                pass

    def _init_app_schema(self) -> None:
        with self._lock:
            self._app_conn.execute("PRAGMA journal_mode=WAL;")
            self._app_conn.execute("PRAGMA busy_timeout=10000;")
            self._app_conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS support_tickets (
                    ticket_id TEXT PRIMARY KEY,
                    submission_id TEXT UNIQUE,
                    customer_message TEXT NOT NULL,
                    predicted_queue TEXT NOT NULL,
                    confirmed_queue TEXT,
                    confirmed_at REAL,
                    review_version INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL,
                    policy_version TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS submission_journal (
                    submission_id TEXT PRIMARY KEY,
                    ticket_id TEXT NOT NULL UNIQUE,
                    customer_message TEXT NOT NULL,
                    tenant_scope TEXT NOT NULL,
                    policy_version TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS simulated_billing_ledger (
                    provider_request_id TEXT PRIMARY KEY,
                    ticket_id TEXT,
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    predicted_queue TEXT,
                    simulated_duration_ms REAL,
                    raw_usage_json TEXT NOT NULL,
                    reconciled INTEGER NOT NULL DEFAULT 0,
                    reconciled_at REAL
                );

                CREATE TABLE IF NOT EXISTS review_outbox (
                    event_id TEXT PRIMARY KEY,
                    ticket_id TEXT NOT NULL,
                    predicted_queue TEXT NOT NULL,
                    confirmed_queue TEXT NOT NULL,
                    is_correct INTEGER NOT NULL,
                    confirmed_at REAL NOT NULL,
                    review_version INTEGER NOT NULL,
                    delivered INTEGER NOT NULL DEFAULT 0,
                    delivered_at REAL,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    last_error TEXT,
                    dead INTEGER NOT NULL DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS provider_spend (
                    provider_request_id TEXT PRIMARY KEY,
                    day TEXT NOT NULL,
                    cost_usd REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_provider_spend_day ON provider_spend(day);
                """
            )
            cols = {
                row["name"]
                for row in self._app_conn.execute("PRAGMA table_info(support_tickets)").fetchall()
            }
            if "submission_id" not in cols:
                self._app_conn.execute("ALTER TABLE support_tickets ADD COLUMN submission_id TEXT")
            if "review_version" not in cols:
                self._app_conn.execute(
                    "ALTER TABLE support_tickets ADD COLUMN review_version INTEGER NOT NULL DEFAULT 0"
                )
            bill_cols = {
                row["name"]
                for row in self._app_conn.execute("PRAGMA table_info(simulated_billing_ledger)").fetchall()
            }
            if "ticket_id" not in bill_cols:
                self._app_conn.execute("ALTER TABLE simulated_billing_ledger ADD COLUMN ticket_id TEXT")
            if "predicted_queue" not in bill_cols:
                self._app_conn.execute("ALTER TABLE simulated_billing_ledger ADD COLUMN predicted_queue TEXT")
            if "simulated_duration_ms" not in bill_cols:
                self._app_conn.execute("ALTER TABLE simulated_billing_ledger ADD COLUMN simulated_duration_ms REAL")
            outbox_cols = {
                row["name"]
                for row in self._app_conn.execute("PRAGMA table_info(review_outbox)").fetchall()
            }
            if "attempts" not in outbox_cols:
                self._app_conn.execute(
                    "ALTER TABLE review_outbox ADD COLUMN attempts INTEGER NOT NULL DEFAULT 0"
                )
            if "last_error" not in outbox_cols:
                self._app_conn.execute("ALTER TABLE review_outbox ADD COLUMN last_error TEXT")
            if "dead" not in outbox_cols:
                self._app_conn.execute(
                    "ALTER TABLE review_outbox ADD COLUMN dead INTEGER NOT NULL DEFAULT 0"
                )
            self._app_conn.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_support_tickets_submission_id "
                "ON support_tickets(submission_id) WHERE submission_id IS NOT NULL"
            )
            self._app_conn.commit()

    @contextmanager
    def _timed_lock(self, lock: threading.RLock | threading.Lock):
        timing: _RequestTiming | None = getattr(self._timing_local, "current", None)
        if timing is None:
            with lock:
                yield
            return
        t0 = time.perf_counter()
        lock.acquire()
        timing.lock_wait_ms += (time.perf_counter() - t0) * 1000.0
        try:
            yield
        finally:
            lock.release()

    def _timed_commit(self) -> None:
        timing: _RequestTiming | None = getattr(self._timing_local, "current", None)
        if timing is None:
            self._app_conn.commit()
            return
        t0 = time.perf_counter()
        self._app_conn.commit()
        timing.commit_ms += (time.perf_counter() - t0) * 1000.0

    def _timed_flush(self, task_id: str | None = None) -> None:
        timing: _RequestTiming | None = getattr(self._timing_local, "current", None)
        t0 = time.perf_counter()
        if task_id is not None and hasattr(self.workflow.recorder, "wait_for_task"):
            self.workflow.recorder.wait_for_task(task_id)
        else:
            self.workflow.recorder.flush()
        if timing is not None:
            timing.flush_ms += (time.perf_counter() - t0) * 1000.0

    def _get_submission_lock(self, submission_id: str) -> threading.Lock:
        with self._submission_locks_guard:
            lock = self._submission_locks.get(submission_id)
            if lock is None:
                lock = threading.Lock()
                self._submission_locks[submission_id] = lock
            return lock

    def _get_ticket_lock(self, ticket_id: str) -> threading.Lock:
        with self._ticket_locks_guard:
            lock = self._ticket_locks.get(ticket_id)
            if lock is None:
                lock = threading.Lock()
                self._ticket_locks[ticket_id] = lock
            return lock

    def _app_write_loop(self) -> None:
        """Batch concurrent support_app.db writes into one synchronous=FULL transaction with per-item savepoints."""
        while not self._write_stop.is_set() or not self._write_queue.empty():
            try:
                first = self._write_queue.get(timeout=0.05)
            except queue.Empty:
                continue
            if first is None:
                break
            batch = [first]
            stop_after = False
            while len(batch) < 32:
                try:
                    nxt = self._write_queue.get_nowait()
                except queue.Empty:
                    break
                if nxt is None:
                    stop_after = True
                    break
                batch.append(nxt)

            with self._lock:
                started_tx = False
                try:
                    self._app_conn.execute("BEGIN IMMEDIATE")
                    started_tx = True
                    for idx, (fn, _ev, slot) in enumerate(batch):
                        sp = f"sp_{idx}"
                        self._app_conn.execute(f"SAVEPOINT {sp}")
                        try:
                            res = fn(self._app_conn)
                            self._app_conn.execute(f"RELEASE SAVEPOINT {sp}")
                            slot.append(("ok", res))
                        except Exception as exc:
                            self._app_conn.execute(f"ROLLBACK TO SAVEPOINT {sp}")
                            self._app_conn.execute(f"RELEASE SAVEPOINT {sp}")
                            slot.append(("err", exc))
                    self._app_conn.execute("COMMIT")
                except Exception as tx_exc:
                    if started_tx:
                        try:
                            self._app_conn.execute("ROLLBACK")
                        except Exception:
                            pass
                    for _fn, _ev, slot in batch:
                        slot.clear()
                        slot.append(("err", tx_exc))
                finally:
                    for _fn, ev, _slot in batch:
                        ev.set()
            if stop_after:
                break

    def _commit_app_write(self, fn: Callable[[sqlite3.Connection], Any]) -> Any:
        """Submit an atomic write to support_app.db and block until durably committed."""
        timing: _RequestTiming | None = getattr(self._timing_local, "current", None)
        t0 = time.perf_counter() if timing is not None else 0.0
        ev = threading.Event()
        slot: list[Any] = []
        self._write_queue.put((fn, ev, slot))
        ev.wait()
        if timing is not None:
            timing.commit_ms += (time.perf_counter() - t0) * 1000.0
        status, value = slot[0]
        if status == "err":
            raise value
        return value

    def get_spend_summary(self) -> tuple[float | None, float | None]:
        """Return (spend_today_usd, daily_spend_cap_usd), or (None, None) on mock provider."""
        if self._provider_config.provider == "mock":
            return None, None
        return self._get_spent_today(utc_day_str()), self._provider_config.daily_spend_cap_usd

    def check_health(self) -> tuple[bool, list[str]]:
        """Run trivial DB reads and verify writer thread is alive; never expose data or error text."""
        failed: list[str] = []
        try:
            with self._timed_lock(self._read_lock):
                self._app_read_conn.execute("SELECT 1").fetchone()
        except Exception:
            failed.append("support_app_db")
        try:
            self.store.has_outcome("__healthz__")
        except Exception:
            failed.append("traces_db")
        if not self._write_thread.is_alive():
            failed.append("writer_thread")
        return len(failed) == 0, failed

    def _get_spent_today(self, day: str) -> float:
        with self._timed_lock(self._read_lock):
            row = self._app_read_conn.execute(
                "SELECT COALESCE(SUM(cost_usd), 0.0) AS total FROM provider_spend WHERE day = ?",
                (day,),
            ).fetchone()
        return float(row["total"]) if row is not None else 0.0

    def _save_pending_bill(
        self,
        *,
        provider_request_id: str,
        provider: str,
        model: str,
        raw_usage: dict[str, Any],
        predicted_queue: str | None = None,
        simulated_duration_ms: float | None = None,
        spend_day: str | None = None,
        spend_cost_usd: float | None = None,
    ) -> None:
        ticket_id = getattr(self._active_dispatch, "ticket_id", None)
        raw_json = json.dumps(raw_usage, sort_keys=True)

        def _write(conn: sqlite3.Connection) -> None:
            conn.execute(
                """
                INSERT OR IGNORE INTO simulated_billing_ledger (
                    provider_request_id, ticket_id, provider, model, predicted_queue,
                    simulated_duration_ms, raw_usage_json, reconciled, reconciled_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 0, NULL)
                """,
                (
                    provider_request_id,
                    ticket_id,
                    provider,
                    model,
                    predicted_queue,
                    simulated_duration_ms,
                    raw_json,
                ),
            )
            if spend_day is not None and spend_cost_usd is not None:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO provider_spend (provider_request_id, day, cost_usd)
                    VALUES (?, ?, ?)
                    """,
                    (provider_request_id, spend_day, float(spend_cost_usd)),
                )

        self._commit_app_write(_write)
        # Crash Boundary 1: provider durably recorded its bill, but support_tickets is NOT saved yet
        _maybe_crash("after_provider_bill_before_ticket_save")

    def drain_review_outbox(self, *, event_id: str | None = None, min_age_s: float = 0.0) -> int:
        """Deliver undelivered review outcomes from support_app.db to TraceStore (idempotent).

        When event_id is provided, delivers only that review event to avoid redundant
        cross-client work under concurrent load. When event_id is None (e.g. startup
        crash recovery), drains all undelivered rows; min_age_s skips rows newer than that
        so the background retry does not race a request's own inline delivery.
        """
        with self._timed_lock(self._read_lock):
            if event_id is not None:
                pending = self._app_read_conn.execute(
                    "SELECT * FROM review_outbox WHERE event_id = ? AND delivered = 0 AND dead = 0",
                    (event_id,),
                ).fetchall()
            else:
                pending = self._app_read_conn.execute(
                    "SELECT * FROM review_outbox WHERE delivered = 0 AND dead = 0 AND confirmed_at <= ? ORDER BY confirmed_at ASC",
                    (time.time() - min_age_s,),
                ).fetchall()
        delivered_count = 0
        for row in pending:
            ev_id = row["event_id"]

            def _record_failure(
                conn: sqlite3.Connection,
                _eid: str = ev_id,
                _err_cls: str = "UnknownError",
                _max_att: int = self._outbox_max_attempts,
            ) -> None:
                conn.execute(
                    """
                    UPDATE review_outbox
                    SET attempts = attempts + 1,
                        last_error = ?,
                        dead = CASE WHEN attempts + 1 >= ? THEN 1 ELSE dead END
                    WHERE event_id = ? AND delivered = 0 AND dead = 0
                    """,
                    (_err_cls, _max_att, _eid),
                )

            try:
                self.workflow.ingest_reviewer_label(
                    ticket_id=row["ticket_id"],
                    is_correct=bool(row["is_correct"]),
                    outcome_definition="reviewer_confirmed_queue",
                    outcome_version="v1",
                    label_source="support_reviewer_ui",
                    metadata={
                        "confirmed_queue": row["confirmed_queue"],
                        "predicted_queue": row["predicted_queue"],
                        "review_version": int(row["review_version"]),
                    },
                    event_id=ev_id,
                    observed_at=float(row["confirmed_at"]),
                )
                self._timed_flush(row["ticket_id"])
            except Exception as exc:
                err_name = type(exc).__name__
                self._commit_app_write(lambda conn, _e=err_name: _record_failure(conn, _err_cls=_e))
                if event_id is not None:
                    raise
                continue

            if not self.store.has_outcome(ev_id):
                self._commit_app_write(lambda conn: _record_failure(conn, _err_cls="OutcomeNotPersisted"))
                continue

            def _mark_delivered(conn: sqlite3.Connection, _eid: str = ev_id) -> None:
                conn.execute(
                    "UPDATE review_outbox SET delivered = 1, delivered_at = ? WHERE event_id = ?",
                    (time.time(), _eid),
                )

            self._commit_app_write(_mark_delivered)
            delivered_count += 1
        return delivered_count

    def outbox_stats(self) -> dict[str, int]:
        """Return {'pending': n, 'dead': n} counts for the review outbox."""
        with self._timed_lock(self._read_lock):
            pending = self._app_read_conn.execute(
                "SELECT COUNT(*) FROM review_outbox WHERE delivered = 0 AND dead = 0"
            ).fetchone()[0]
            dead = self._app_read_conn.execute(
                "SELECT COUNT(*) FROM review_outbox WHERE delivered = 0 AND dead = 1"
            ).fetchone()[0]
        return {"pending": int(pending), "dead": int(dead)}

    def requeue_outbox_event(self, event_id: str) -> bool:
        """Reset dead=0, attempts=0 for one exact event_id so the retry loop delivers it."""

        def _requeue(conn: sqlite3.Connection) -> bool:
            cur = conn.execute(
                "UPDATE review_outbox SET dead = 0, attempts = 0 WHERE event_id = ?",
                (event_id,),
            )
            return cur.rowcount > 0

        return bool(self._commit_app_write(_requeue))

    def close(self) -> None:
        if self._backup_thread is not None:
            self._backup_stop.set()
            self._backup_thread.join(timeout=10.0)
        self._outbox_stop.set()
        self._outbox_thread.join(timeout=5.0)
        self.workflow.close()
        self.store.close()
        self.registry.close()
        self._write_stop.set()
        self._write_queue.put(None)
        self._write_thread.join(timeout=5.0)
        with self._read_lock:
            self._app_read_conn.close()
        with self._lock:
            self._app_conn.close()

    def submit_ticket(
        self,
        text: str,
        *,
        tenant_scope: str = "local_pilot",
        submission_id: str | None = None,
    ) -> tuple[dict[str, Any], bool]:
        """Assign an opaque ticket ID, classify via V1 workflow, and save as pending review.

        Returns (receipt, created_new). If submission_id was already submitted, returns
        the existing ticket receipt with created_new=False without calling the provider again.
        """
        cleaned = text.strip()
        if not cleaned:
            raise ValueError("Customer message must not be empty.")

        sub_id = submission_id.strip() if submission_id else None
        if sub_id == "":
            sub_id = None

        sub_lock = self._get_submission_lock(sub_id) if sub_id else None
        if sub_lock is not None:
            sub_lock.acquire()
        try:
            if sub_id is not None:
                with self._timed_lock(self._read_lock):
                    existing = self._app_read_conn.execute(
                        "SELECT ticket_id FROM support_tickets WHERE submission_id = ?",
                        (sub_id,),
                    ).fetchone()
                    if existing is not None:
                        return self.get_ticket_receipt(existing["ticket_id"]), False

                    # Check durable submission_journal for a prior interrupted dispatch (Boundary 1 recovery)
                    journal = self._app_read_conn.execute(
                        "SELECT * FROM submission_journal WHERE submission_id = ?",
                        (sub_id,),
                    ).fetchone()
                if journal is not None:
                    return self._recover_interrupted_submission(journal), False

            ticket_id = f"tkt_{uuid4().hex[:12]}"
            policy_ver = self.registry.get_active_policy(self.feature_id).policy_version
            created_at = time.time()

            # Durably link submission_id -> ticket_id BEFORE dispatching to the provider
            if sub_id is not None:
                def _write_journal(conn: sqlite3.Connection) -> None:
                    conn.execute(
                        """
                        INSERT INTO submission_journal (
                            submission_id, ticket_id, customer_message, tenant_scope,
                            policy_version, status, created_at
                        ) VALUES (?, ?, ?, ?, ?, 'dispatched', ?)
                        """,
                        (sub_id, ticket_id, cleaned, tenant_scope, policy_ver, created_at),
                    )

                self._commit_app_write(_write_journal)

            self._active_dispatch.ticket_id = ticket_id
            if hasattr(self._provider, "clear_last_error_type"):
                self._provider.clear_last_error_type()
            try:
                result = self.workflow.classify_ticket(
                    ticket_id=ticket_id,
                    tenant_scope=tenant_scope,
                    ticket_input={"ticket_id": ticket_id, "tenant_scope": tenant_scope, "text": cleaned},
                )
            except ProviderError as exc:
                last_err = (
                    self._provider.get_last_error_type()
                    if hasattr(self._provider, "get_last_error_type")
                    else None
                )
                out_exc = (
                    ProviderError("daily spend cap reached", error_type="budget_exceeded", retryable=False)
                    if last_err == "budget_exceeded"
                    else exc
                )
                # Failure safety: if the provider failed without recording a bill, clear the
                # dispatched journal row so a resubmission with the same submission_id succeeds.
                if sub_id is not None:
                    with self._timed_lock(self._read_lock):
                        billed = self._app_read_conn.execute(
                            "SELECT 1 FROM simulated_billing_ledger WHERE ticket_id = ? LIMIT 1",
                            (ticket_id,),
                        ).fetchone()
                    if billed is None:
                        def _clear_journal(conn: sqlite3.Connection) -> None:
                            conn.execute(
                                "DELETE FROM submission_journal WHERE submission_id = ? AND status = 'dispatched'",
                                (sub_id,),
                            )

                        self._commit_app_write(_clear_journal)
                raise out_exc from exc
            finally:
                self._active_dispatch.ticket_id = None

            predicted = json.loads(result.output_text)["queue"]
            self._timed_flush(ticket_id)

            def _write_ticket(conn: sqlite3.Connection) -> None:
                conn.execute(
                    """
                    INSERT INTO support_tickets (
                        ticket_id, submission_id, customer_message, predicted_queue,
                        confirmed_queue, confirmed_at, review_version, created_at, policy_version
                    ) VALUES (?, ?, ?, ?, NULL, NULL, 0, ?, ?)
                    """,
                    (ticket_id, sub_id, cleaned, predicted, created_at, result.policy_version),
                )
                if sub_id is not None:
                    conn.execute(
                        "UPDATE submission_journal SET status = 'completed' WHERE submission_id = ?",
                        (sub_id,),
                    )

            self._commit_app_write(_write_ticket)
            return self.get_ticket_receipt(ticket_id), True
        finally:
            if sub_lock is not None:
                sub_lock.release()

    def _recover_interrupted_submission(self, journal: sqlite3.Row) -> dict[str, Any]:
        """Recover a submission whose process crashed after dispatch before ticket receipt save."""
        ticket_id = journal["ticket_id"]
        sub_id = journal["submission_id"]
        with self._lock:
            bill = self._app_conn.execute(
                "SELECT * FROM simulated_billing_ledger WHERE ticket_id = ? ORDER BY rowid DESC LIMIT 1",
                (ticket_id,),
            ).fetchone()

        if bill is not None and bill["predicted_queue"]:
            # Prior provider operation completed and billed; recover without calling provider again!
            predicted = bill["predicted_queue"]
            dur_ms = bill["simulated_duration_ms"]
            from llm_optimizer.models import CacheDisposition, TaskRecord, TaskStatus, UsageRecord

            # Ensure TraceStore has the task & pending usage record linked to provider_request_id
            existing_tasks = [t for t in self.store.get_tasks(feature_id=self.feature_id) if t.task_id == ticket_id]
            if not existing_tasks:
                self.store.upsert_task(
                    TaskRecord(
                        task_id=ticket_id,
                        feature_id=self.feature_id,
                        tenant_scope=journal["tenant_scope"],
                        policy_version=journal["policy_version"],
                        experiment_arm="baseline",
                        start_ts=float(journal["created_at"]),
                        end_ts=float(journal["created_at"]) + (dur_ms or 0.0) / 1000.0,
                        duration_ms=dur_ms,
                        status=TaskStatus.OK,
                        cache_disposition=CacheDisposition.DISABLED,
                    )
                )
            existing_usage = self.store.get_usage_for_task(ticket_id, primary_only=True)
            if not existing_usage:
                self.store.record_usage(
                    UsageRecord(
                        event_id=f"recov_usg_{bill['provider_request_id']}",
                        attempt_id=f"att_recov_{bill['provider_request_id']}",
                        task_id=ticket_id,
                        provider=bill["provider"],
                        model=bill["model"],
                        provider_request_id=bill["provider_request_id"],
                        model_revision=None,
                        input_tokens_ordinary=None,
                        input_tokens_cached_read=None,
                        input_tokens_cache_write=None,
                        output_tokens=None,
                        hidden_reasoning_tokens=None,
                        billed_units={},
                        cost_usd=None,
                        currency="USD",
                        price_version="v1",
                        usage_completeness=UsageCompleteness.UNKNOWN,
                        observed_at=float(journal["created_at"]),
                    )
                )
            def _write_recovered(conn: sqlite3.Connection) -> None:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO support_tickets (
                        ticket_id, submission_id, customer_message, predicted_queue,
                        confirmed_queue, confirmed_at, review_version, created_at, policy_version
                    ) VALUES (?, ?, ?, ?, NULL, NULL, 0, ?, ?)
                    """,
                    (
                        ticket_id,
                        sub_id,
                        journal["customer_message"],
                        predicted,
                        float(journal["created_at"]),
                        journal["policy_version"],
                    ),
                )
                conn.execute(
                    "UPDATE submission_journal SET status = 'recovered' WHERE submission_id = ?",
                    (sub_id,),
                )

            self._commit_app_write(_write_recovered)
            return self.get_ticket_receipt(ticket_id)

        # Ambiguous crash (no provider bill recorded yet): preserve explicit unresolved state
        def _write_unresolved(conn: sqlite3.Connection) -> None:
            conn.execute(
                "UPDATE submission_journal SET status = 'unresolved' WHERE submission_id = ?",
                (sub_id,),
            )

        self._commit_app_write(_write_unresolved)
        return {
            "data_source": "simulated_mock",
            "ticket_id": ticket_id,
            "submission_id": sub_id,
            "status": "unresolved_attempt",
            "review_status": "pending",
            "billing_status": "pending",
            "message": "Prior submission was interrupted before provider confirmation; manual reconciliation required.",
        }

    def review_ticket(
        self,
        ticket_id: str,
        confirmed_queue: str,
        *,
        expected_review_version: int | None = None,
    ) -> dict[str, Any]:
        """Confirm or correct the queue while preserving the original predicted_queue.

        Raises ReviewConflictError if another reviewer already saved a review (or if
        expected_review_version does not match the current saved version).
        """
        if confirmed_queue not in VALID_QUEUES:
            raise ValueError(f"confirmed_queue must be one of {VALID_QUEUES}")
        target_ver = 0 if expected_review_version is None else expected_review_version

        def _write_review(conn: sqlite3.Connection) -> tuple[str, Any]:
            row = conn.execute(
                "SELECT predicted_queue, confirmed_queue, review_version FROM support_tickets WHERE ticket_id = ?",
                (ticket_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Ticket not found: '{ticket_id}'")
            predicted = row["predicted_queue"]
            current_ver = int(row["review_version"])

            if current_ver != target_ver:
                return (
                    "conflict",
                    f"Review conflict on '{ticket_id}': expected review_version={target_ver}, "
                    f"but saved version is {current_ver} (confirmed_queue='{row['confirmed_queue']}').",
                )

            confirmed_at = time.time()
            new_ver = current_ver + 1
            ev_id = f"rev_{ticket_id}_v{new_ver}"
            cur = conn.execute(
                """
                UPDATE support_tickets
                SET confirmed_queue = ?, confirmed_at = ?, review_version = ?
                WHERE ticket_id = ? AND review_version = ?
                """,
                (confirmed_queue, confirmed_at, new_ver, ticket_id, target_ver),
            )
            if cur.rowcount == 0:
                return ("conflict", f"Concurrent review conflict on '{ticket_id}'.")
            # Atomic transactional outbox: save business review AND pending optimizer event together
            conn.execute(
                """
                INSERT OR IGNORE INTO review_outbox (
                    event_id, ticket_id, predicted_queue, confirmed_queue,
                    is_correct, confirmed_at, review_version, delivered, delivered_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 0, NULL)
                """,
                (
                    ev_id,
                    ticket_id,
                    predicted,
                    confirmed_queue,
                    1 if predicted == confirmed_queue else 0,
                    confirmed_at,
                    new_ver,
                ),
            )
            return ("ok", ev_id)

        outcome_kind, outcome_val = self._commit_app_write(_write_review)
        if outcome_kind == "conflict":
            saved = self.get_ticket_receipt(ticket_id)
            raise ReviewConflictError(outcome_val, saved_receipt=saved)
        event_id = outcome_val

        # Crash Boundary 2: review saved in support_app.db + outbox, NOT yet delivered to traces.db
        _maybe_crash("after_review_commit_before_optimizer_outcome")

        self.drain_review_outbox(event_id=event_id)
        return self.get_ticket_receipt(ticket_id)

    def reconcile_ticket_billing(self, ticket_id: str) -> dict[str, Any]:
        """Reconcile all provider attempts for a ticket from the simulated billing ledger (idempotent)."""
        ticket_lock = self._get_ticket_lock(ticket_id)
        with self._timed_lock(ticket_lock):
            with self._timed_lock(self._read_lock):
                row = self._app_read_conn.execute(
                    "SELECT ticket_id FROM support_tickets WHERE ticket_id = ?",
                    (ticket_id,),
                ).fetchone()
            if row is None:
                raise KeyError(f"Ticket not found: '{ticket_id}'")

            self._timed_flush(ticket_id)
            usages = self.store.get_usage_for_task(ticket_id, primary_only=True)
            for u in usages:
                if not u.provider_request_id:
                    continue
                with self._timed_lock(self._read_lock):
                    bill_row = self._app_read_conn.execute(
                        "SELECT provider, model, raw_usage_json, reconciled FROM simulated_billing_ledger WHERE provider_request_id = ?",
                        (u.provider_request_id,),
                    ).fetchone()
                if bill_row is None:
                    continue
                if u.usage_completeness != UsageCompleteness.COMPLETE or u.cost_usd is None:
                    self.workflow.ingest_billing_reconciliation(
                        attempt_id=u.attempt_id,
                        task_id=ticket_id,
                        provider=bill_row["provider"],
                        model=bill_row["model"],
                        raw_usage=json.loads(bill_row["raw_usage_json"]),
                        provider_request_id=u.provider_request_id,
                        event_id=f"recon_{u.attempt_id}",
                    )
                    # Crash Boundary 3: reconciled charge committed in traces.db, ledger still pending
                    _maybe_crash("after_optimizer_reconcile_before_ledger_mark")
                if not bill_row["reconciled"]:
                    req_id = u.provider_request_id

                    def _mark_reconciled(conn: sqlite3.Connection, _rid: str = req_id) -> None:
                        conn.execute(
                            "UPDATE simulated_billing_ledger SET reconciled = 1, reconciled_at = ? WHERE provider_request_id = ?",
                            (time.time(), _rid),
                        )

                    self._commit_app_write(_mark_reconciled)
        return self.get_ticket_receipt(ticket_id)

    def list_tickets(self) -> list[dict[str, Any]]:
        with self._timed_lock(self._read_lock):
            rows = self._app_read_conn.execute(
                "SELECT ticket_id FROM support_tickets ORDER BY created_at DESC"
            ).fetchall()
        return [self.get_ticket_receipt(r["ticket_id"]) for r in rows]

    def get_ticket_receipt(self, ticket_id: str) -> dict[str, Any]:
        """Join support app ticket state with optimizer trace, usage, and outcome by ticket_id."""
        with self._timed_lock(self._read_lock):
            row = self._app_read_conn.execute(
                "SELECT * FROM support_tickets WHERE ticket_id = ?",
                (ticket_id,),
            ).fetchone()
        if row is None:
            raise KeyError(f"Ticket not found: '{ticket_id}'")

        task = self.store.get_task(ticket_id)
        usages = self.store.get_usage_for_task(ticket_id, primary_only=True)
        outcome = self.store.get_latest_outcome_for_task(
            ticket_id,
            outcome_definition="reviewer_confirmed_queue",
        )

        all_billed = bool(usages) and all(
            u.usage_completeness == UsageCompleteness.COMPLETE and u.cost_usd is not None
            for u in usages
        )
        total_cost = round(sum(u.cost_usd for u in usages if u.cost_usd is not None), 8) if all_billed else None

        confirmed_queue = row["confirmed_queue"]
        matched: bool | None = None
        if outcome is not None and outcome.success is not None:
            matched = outcome.success
        elif confirmed_queue is not None:
            matched = row["predicted_queue"] == confirmed_queue

        return {
            "data_source": "simulated_mock",
            "ticket_id": ticket_id,
            "submission_id": row["submission_id"],
            "customer_message": row["customer_message"],
            "policy_version": row["policy_version"],
            "created_at": row["created_at"],
            "predicted_queue": row["predicted_queue"],
            "confirmed_queue": confirmed_queue,
            "confirmed_at": row["confirmed_at"],
            "review_version": int(row["review_version"]),
            "review_status": "reviewed" if confirmed_queue is not None else "pending",
            "matched": matched,
            "simulated_duration_ms": task.duration_ms if task is not None else None,
            "billing_status": "reconciled" if all_billed else "pending",
            "simulated_total_cost_usd": total_cost,
            "attempts": [
                {
                    "attempt_id": u.attempt_id,
                    "provider_request_id": u.provider_request_id,
                    "provider": u.provider,
                    "model": u.model,
                    "simulated_cost_usd": u.cost_usd,
                    "usage_completeness": u.usage_completeness.value,
                }
                for u in usages
            ],
        }


INDEX_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Support Ticket Review — V1 Pilot Backend</title>
<style>
  :root {
    --bg: #0c1220; --panel: #131c31; --panel-2: #1a2540; --border: #2a3a5e;
    --text: #e6edf7; --muted: #93a4c3; --accent: #38bdf8;
    --green: #22c55e; --amber: #f59e0b; --red: #ef4444;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--text); line-height: 1.45; }
  header { padding: 18px 24px; border-bottom: 1px solid var(--border); background: #10182b; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; }
  header h1 { margin: 0; font-size: 19px; }
  .sim-banner { background: rgba(245, 158, 11, 0.16); color: #fbbf24; border: 1px solid #f59e0b; padding: 5px 10px; border-radius: 6px; font-size: 12px; font-weight: 600; }
  main { max-width: 1180px; margin: 0 auto; padding: 20px 24px 48px; display: grid; grid-template-columns: 360px 1fr; gap: 20px; }
  @media (max-width: 860px) { main { grid-template-columns: 1fr; } }
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 16px; }
  h2 { margin: 0 0 10px; font-size: 15px; }
  h3 { margin: 14px 0 8px; font-size: 13px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
  textarea, select { width: 100%; background: var(--panel-2); color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 9px 10px; font-family: inherit; font-size: 13.5px; }
  textarea { min-height: 82px; resize: vertical; }
  button { background: var(--accent); color: #061224; border: none; border-radius: 8px; padding: 8px 13px; font-size: 13px; font-weight: 600; cursor: pointer; }
  button:hover { filter: brightness(1.08); }
  button.secondary { background: var(--panel-2); color: var(--text); border: 1px solid var(--border); }
  .row { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; margin-top: 10px; }
  .ticket-item { padding: 10px; border: 1px solid var(--border); border-radius: 8px; background: var(--panel-2); margin-bottom: 8px; cursor: pointer; }
  .ticket-item:hover, .ticket-item.selected { border-color: var(--accent); }
  .ticket-id { font-family: ui-monospace, Consolas, monospace; font-size: 12px; color: var(--accent); }
  .ticket-msg { font-size: 13px; margin: 4px 0; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .pill { display: inline-block; font-size: 11px; padding: 2px 7px; border-radius: 999px; font-weight: 600; margin-right: 4px; }
  .p-pending { background: rgba(245, 158, 11, 0.18); color: #fbbf24; }
  .p-match { background: rgba(34, 197, 94, 0.18); color: #4ade80; }
  .p-miss { background: rgba(239, 68, 68, 0.18); color: #f87171; }
  .p-billed { background: rgba(56, 189, 248, 0.18); color: #7dd3fc; }
  .kv { display: grid; grid-template-columns: 185px 1fr; gap: 6px 12px; font-size: 13.5px; margin: 12px 0; }
  .kv .k { color: var(--muted); }
  .kv .v { font-family: ui-monospace, Consolas, monospace; }
  .msg-box { background: var(--panel-2); border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px; font-size: 13.5px; margin: 8px 0 12px; }
  table { width: 100%; border-collapse: collapse; font-size: 12.5px; margin-top: 8px; }
  th, td { text-align: left; padding: 7px 8px; border-bottom: 1px solid var(--border); font-family: ui-monospace, Consolas, monospace; }
  th { color: var(--muted); font-family: inherit; }
  .muted { color: var(--muted); font-size: 13px; }
</style>
</head>
<body>
<header>
  <h1>Support Ticket Review App (V1 Pilot Backend)</h1>
  <div class="sim-banner">SIMULATED MOCK CHARGES &amp; LATENCY — Ticket text stays in support_app.db; optimizer joins by ticket_id</div>
</header>
<main>
  <section class="card">
    <h2>1. Submit Ticket</h2>
    <textarea id="msgInput" placeholder="Enter customer message (e.g., I was charged twice on invoice #8821)..."></textarea>
    <div class="row">
      <button id="submitBtn">Classify &amp; Save Ticket</button>
    </div>

    <h3>Pending Review (<span id="pendingCount">0</span>)</h3>
    <div id="pendingList"></div>

    <h3>Reviewed (<span id="reviewedCount">0</span>)</h3>
    <div id="reviewedList"></div>
  </section>

  <section class="card" id="detailPanel">
    <h2>2. Review &amp; Durable Receipt</h2>
    <p class="muted">Select a ticket on the left or submit a new ticket to inspect its prediction, confirm/correct its queue, and reconcile simulated billing.</p>
  </section>
</main>
<script>
let tickets = [];
let selectedId = null;

async function api(path, opts = {}) {
  const res = await fetch(path, { headers: { "Content-Type": "application/json" }, ...opts });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || "Request failed");
  return data;
}

function fmtTime(ts) {
  return ts ? new Date(ts * 1000).toLocaleString() : "—";
}

function renderLists() {
  const pending = tickets.filter(t => t.review_status === "pending");
  const reviewed = tickets.filter(t => t.review_status === "reviewed");
  document.getElementById("pendingCount").textContent = pending.length;
  document.getElementById("reviewedCount").textContent = reviewed.length;

  function makeList(elId, list) {
    const el = document.getElementById(elId);
    if (!list.length) { el.innerHTML = '<div class="muted">None</div>'; return; }
    el.innerHTML = list.map(t => {
      const revPill = t.review_status === "pending"
        ? '<span class="pill p-pending">Review Pending</span>'
        : (t.matched ? '<span class="pill p-match">Match</span>' : '<span class="pill p-miss">Miss</span>');
      const billPill = t.billing_status === "pending"
        ? '<span class="pill p-pending">Billing Pending</span>'
        : `<span class="pill p-billed">Sim $${t.simulated_total_cost_usd.toFixed(6)}</span>`;
      return `<div class="ticket-item ${t.ticket_id === selectedId ? "selected" : ""}" data-id="${t.ticket_id}">
        <div class="ticket-id">${t.ticket_id} &middot; pred: ${t.predicted_queue}</div>
        <div class="ticket-msg">${escapeHtml(t.customer_message)}</div>
        <div>${revPill}${billPill}</div>
      </div>`;
    }).join("");
    el.querySelectorAll(".ticket-item").forEach(item => {
      item.addEventListener("click", () => { selectedId = item.dataset.id; renderLists(); renderDetail(); });
    });
  }
  makeList("pendingList", pending);
  makeList("reviewedList", reviewed);
}

function escapeHtml(s) {
  return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

function renderDetail() {
  const panel = document.getElementById("detailPanel");
  const t = tickets.find(x => x.ticket_id === selectedId);
  if (!t) {
    panel.innerHTML = '<h2>2. Review &amp; Durable Receipt</h2><p class="muted">Select a ticket on the left.</p>';
    return;
  }
  const matchText = t.review_status === "pending" ? "Pending review" : (t.matched ? "MATCH" : "MISS (corrected)");
  const billText = t.billing_status === "pending"
    ? "Pending reconciliation"
    : `$${t.simulated_total_cost_usd.toFixed(6)} (simulated)`;
  const rows = t.attempts.map(a => `<tr>
    <td>${a.attempt_id}</td>
    <td>${a.provider_request_id || "—"}</td>
    <td>${a.provider}/${a.model}</td>
    <td>${a.simulated_cost_usd !== null ? "$" + a.simulated_cost_usd.toFixed(6) : "pending"}</td>
    <td>${a.usage_completeness}</td>
  </tr>`).join("");

  panel.innerHTML = `
    <h2>Durable Receipt: <span class="ticket-id">${t.ticket_id}</span></h2>
    <div class="msg-box">${escapeHtml(t.customer_message)}</div>
    <div class="kv">
      <div class="k">Data source</div><div class="v">${t.data_source} (simulated)</div>
      <div class="k">Policy version</div><div class="v">${t.policy_version}</div>
      <div class="k">Original prediction</div><div class="v">${t.predicted_queue}</div>
      <div class="k">Confirmed queue</div><div class="v">${t.confirmed_queue || "Pending review"}</div>
      <div class="k">Outcome</div><div class="v">${matchText}</div>
      <div class="k">Confirmed at</div><div class="v">${fmtTime(t.confirmed_at)}</div>
      <div class="k">End-to-end latency</div><div class="v">${t.simulated_duration_ms !== null ? t.simulated_duration_ms.toFixed(2) + " ms (simulated)" : "—"}</div>
      <div class="k">Total cost across attempts</div><div class="v">${billText}</div>
    </div>

    <h3>Reviewer Confirmation / Correction</h3>
    <div class="row">
      <select id="queueSelect" style="max-width:220px;">
        ${["billing","technical","account","shipping"].map(q => `<option value="${q}" ${(t.confirmed_queue || t.predicted_queue) === q ? "selected" : ""}>${q}</option>`).join("")}
      </select>
      <button id="reviewBtn">Save Confirmed Queue</button>
      <button id="reconcileBtn" class="secondary">${t.billing_status === "pending" ? "Reconcile Simulated Bill" : "Re-run Reconcile (Idempotent)"}</button>
    </div>

    <h3>Provider Attempts (Joined by ticket_id)</h3>
    <table>
      <thead><tr><th>Attempt ID</th><th>Provider Request ID</th><th>Model</th><th>Sim Cost</th><th>Usage</th></tr></thead>
      <tbody>${rows || '<tr><td colspan="5">No attempts</td></tr>'}</tbody>
    </table>
  `;

  document.getElementById("reviewBtn").addEventListener("click", async () => {
    const q = document.getElementById("queueSelect").value;
    const updated = await api(`/api/tickets/${t.ticket_id}/review`, {
      method: "POST",
      body: JSON.stringify({ confirmed_queue: q }),
    });
    upsertLocal(updated);
  });
  document.getElementById("reconcileBtn").addEventListener("click", async () => {
    const updated = await api(`/api/tickets/${t.ticket_id}/reconcile`, { method: "POST", body: "{}" });
    upsertLocal(updated);
  });
}

function upsertLocal(rec) {
  const idx = tickets.findIndex(x => x.ticket_id === rec.ticket_id);
  if (idx >= 0) tickets[idx] = rec; else tickets.unshift(rec);
  selectedId = rec.ticket_id;
  renderLists();
  renderDetail();
}

document.getElementById("submitBtn").addEventListener("click", async () => {
  const box = document.getElementById("msgInput");
  if (!box.value.trim()) return;
  const subId = "ui_" + Date.now() + "_" + Math.random().toString(16).slice(2, 10);
  const created = await api("/api/tickets", { method: "POST", body: JSON.stringify({ text: box.value, submission_id: subId }) });
  box.value = "";
  upsertLocal(created);
});

async function refresh() {
  const data = await api("/api/tickets");
  tickets = data.tickets;
  if (!selectedId && tickets.length) selectedId = tickets[0].ticket_id;
  renderLists();
  renderDetail();
}
refresh();
</script>
</body>
</html>
"""


def create_review_server(
    data_dir: str | Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    max_in_flight: int = 32,
    capacity_timeout_s: float = 0.5,
    auth_config: AuthConfig | None = None,
    max_body_bytes: int = 65_536,
    provider_config: ProviderConfig | None = None,
    backup_dir: str | Path | None = None,
    backup_interval_s: float = 3600.0,
    backup_keep: int = 14,
    log_stream: Any = None,
) -> tuple[ThreadingHTTPServer, TicketReviewBackend]:
    """Create a local HTTP server bound to a persistent TicketReviewBackend."""
    resolved_auth = AuthConfig.from_env() if auth_config is None else auth_config
    if not is_loopback_host(host) and not resolved_auth.enabled:
        raise ValueError(
            f"Refusing to bind to non-loopback host '{host}' without authentication configured. "
            "Set LLM_OPT_SUBMITTER_TOKENS / LLM_OPT_REVIEWER_TOKENS (or *_TOKEN_HASHES), "
            "or bind to 127.0.0.1 behind a TLS reverse proxy."
        )
    resolved_provider = ProviderConfig.from_env() if provider_config is None else provider_config

    backend = TicketReviewBackend(
        data_dir,
        max_in_flight=max_in_flight,
        capacity_timeout_s=capacity_timeout_s,
        provider_config=resolved_provider,
        backup_dir=backup_dir,
        backup_interval_s=backup_interval_s,
        backup_keep=backup_keep,
    )
    metrics = MetricsRegistry(max_latency_samples=500)

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return  # keep console quiet unless errors occur

        def _begin_request(self) -> None:
            self._req_id = f"req_{uuid4().hex[:16]}"
            self._req_start = time.perf_counter()
            self._req_path = urllib.parse.urlparse(self.path).path

        def _record_and_log(self, status: int) -> None:
            dur_ms = (time.perf_counter() - self._req_start) * 1000.0
            metrics.record(int(status), dur_ms)
            emit_request_log(
                request_id=self._req_id,
                method=self.command,
                path=self._req_path,
                status=int(status),
                duration_ms=dur_ms,
                stream=log_stream,
            )

        def _send_security_headers(self, *, is_api: bool) -> None:
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'",
            )
            if is_api:
                self.send_header("Cache-Control", "no-store")

        def _send_json(
            self,
            payload: dict[str, Any],
            status: int = HTTPStatus.OK,
            *,
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("X-Request-ID", self._req_id)
            self._send_security_headers(is_api=True)
            timing: _RequestTiming | None = getattr(backend._timing_local, "current", None)
            if timing is not None:
                self.send_header("Server-Timing", timing.header_value())
            for k, v in (extra_headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(raw)
            self._record_and_log(int(status))

        def _drain_request_body(self, max_drain_bytes: int = 131_072) -> None:
            """Drain small unread request bodies so Windows/HTTP clients read 401/403/413/503 instead of TCP RST."""
            try:
                length = int(self.headers.get("Content-Length") or "0")
            except ValueError:
                return
            if 0 < length <= max_drain_bytes:
                try:
                    self.rfile.read(length)
                except Exception:
                    pass

        def _authorize(self, required_role: str | None = None) -> bool:
            if not resolved_auth.enabled:
                return True
            token = AuthConfig.extract_token(self.headers)
            roles = resolved_auth.authenticate(token)
            if roles is None:
                self._drain_request_body()
                self._send_json(
                    {"error": "Unauthorized"},
                    HTTPStatus.UNAUTHORIZED,
                    extra_headers={"WWW-Authenticate": "Bearer"},
                )
                return False
            if required_role is not None and required_role not in roles:
                self._drain_request_body()
                self._send_json(
                    {"error": f"Forbidden: '{required_role}' role required."},
                    HTTPStatus.FORBIDDEN,
                )
                return False
            return True

        def _read_json(self) -> dict[str, Any]:
            raw_len = self.headers.get("Content-Length") or "0"
            try:
                length = int(raw_len)
            except ValueError as exc:
                raise ValueError("Invalid Content-Length header.") from exc
            if length < 0:
                raise ValueError("Invalid Content-Length header.")
            if length > max_body_bytes:
                raise PayloadTooLargeError(f"Request body exceeds limit of {max_body_bytes} bytes.")
            if length == 0:
                return {}
            return json.loads(self.rfile.read(length).decode("utf-8"))

        def _acquire_capacity(self) -> bool:
            if backend._capacity_timeout_s > 0:
                return backend._capacity_sem.acquire(blocking=True, timeout=backend._capacity_timeout_s)
            return backend._capacity_sem.acquire(blocking=False)

        def do_GET(self) -> None:
            self._begin_request()
            path = self._req_path
            if path == "/healthz":
                healthy, failed = backend.check_health()
                if healthy:
                    self._send_json({"status": "ok"}, HTTPStatus.OK)
                else:
                    self._send_json({"status": "unhealthy", "failed": failed}, HTTPStatus.SERVICE_UNAVAILABLE)
                return
            if path == "/metrics":
                if not self._authorize(required_role=ROLE_REVIEWER):
                    return
                outbox = backend.outbox_stats()
                spend_today, spend_cap = backend.get_spend_summary()
                snap = metrics.snapshot(
                    outbox_pending=outbox["pending"],
                    outbox_dead=outbox["dead"],
                    spend_today_usd=spend_today,
                    daily_spend_cap_usd=spend_cap,
                )
                self._send_json(snap, HTTPStatus.OK)
                return
            if path == "/" or path == "/index.html":
                if not self._authorize(required_role=None):
                    return
                raw = INDEX_HTML.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("X-Request-ID", self._req_id)
                self._send_security_headers(is_api=False)
                self.end_headers()
                self.wfile.write(raw)
                self._record_and_log(int(HTTPStatus.OK))
                return
            if not self._authorize(required_role=None):
                return
            if not self._acquire_capacity():
                self._send_json(
                    {"error": "Server at capacity; retry later.", "retryable": True},
                    HTTPStatus.SERVICE_UNAVAILABLE,
                    extra_headers={"Retry-After": "1"},
                )
                return
            backend.enter_in_flight()
            backend._timing_local.current = _RequestTiming()
            try:
                if path == "/api/tickets":
                    self._send_json({"tickets": backend.list_tickets()})
                    return
                if path.startswith("/api/tickets/"):
                    tid = path.split("/")[3]
                    try:
                        self._send_json(backend.get_ticket_receipt(tid))
                    except KeyError as exc:
                        self._send_json({"error": str(exc)}, HTTPStatus.NOT_FOUND)
                    return
                self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)
            finally:
                backend._timing_local.current = None
                backend.exit_in_flight()
                backend._capacity_sem.release()

        def do_POST(self) -> None:
            self._begin_request()
            path = self._req_path
            parts = [p for p in path.split("/") if p]
            required_role: str | None = None
            if path == "/api/tickets":
                required_role = ROLE_SUBMITTER
            elif len(parts) == 4 and parts[0] == "api" and parts[1] == "tickets" and parts[3] in ("review", "reconcile"):
                required_role = ROLE_REVIEWER

            if not self._authorize(required_role=required_role):
                return

            if not self._acquire_capacity():
                # Drain small request body so HTTP/1.1 clients read 503 cleanly instead of TCP RST
                length = int(self.headers.get("Content-Length") or "0")
                if 0 < length <= max_body_bytes:
                    self.rfile.read(length)
                self._send_json(
                    {"error": "Server at capacity; retry later.", "retryable": True},
                    HTTPStatus.SERVICE_UNAVAILABLE,
                    extra_headers={"Retry-After": "1"},
                )
                return
            backend.enter_in_flight()
            backend._timing_local.current = _RequestTiming()
            try:
                body = self._read_json()
                if path == "/api/tickets":
                    sub_id = body.get("submission_id") or self.headers.get("Idempotency-Key")
                    rec, created_new = backend.submit_ticket(
                        body.get("text", ""),
                        submission_id=sub_id,
                    )
                    self._send_json(rec, HTTPStatus.CREATED if created_new else HTTPStatus.OK)
                    return
                if len(parts) == 4 and parts[0] == "api" and parts[1] == "tickets":
                    tid, action = parts[2], parts[3]
                    if action == "review":
                        rec = backend.review_ticket(
                            tid,
                            body.get("confirmed_queue", ""),
                            expected_review_version=body.get("expected_review_version"),
                        )
                        self._send_json(rec)
                        return
                    if action == "reconcile":
                        rec = backend.reconcile_ticket_billing(tid)
                        self._send_json(rec)
                        return
                self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)
            except PayloadTooLargeError as exc:
                self._drain_request_body()
                self._send_json({"error": str(exc)}, HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
            except ProviderError as exc:
                if exc.error_type == "budget_exceeded":
                    self._send_json(
                        {"error": "daily spend cap reached", "retryable": False},
                        HTTPStatus.SERVICE_UNAVAILABLE,
                    )
                else:
                    self._send_json(
                        {"error": "Upstream provider request failed."},
                        HTTPStatus.BAD_GATEWAY,
                    )
            except ReviewConflictError as exc:
                self._send_json(
                    {"error": str(exc), "saved_receipt": exc.saved_receipt},
                    HTTPStatus.CONFLICT,
                )
            except KeyError as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.NOT_FOUND)
            except ValueError as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            finally:
                backend._timing_local.current = None
                backend.exit_in_flight()
                backend._capacity_sem.release()

    class _ReviewHTTPServer(ThreadingHTTPServer):
        request_queue_size = 128
        daemon_threads = True

    server = _ReviewHTTPServer((host, port), _Handler)
    return server, backend

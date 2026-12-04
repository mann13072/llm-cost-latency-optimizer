"""SQLite trace/cost store and non-blocking async event recorder."""

from __future__ import annotations

import json
import queue
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from llm_optimizer.models import (
    CacheDisposition,
    OutcomeRecord,
    SpanRecord,
    TaskRecord,
    TaskStatus,
    UsageCompleteness,
    UsageRecord,
)


class TraceStore:
    """Durable SQLite store for tasks, spans/attempts, usage, and outcomes.

    Deduplicates event redelivery by event_id using INSERT OR IGNORE.
    """

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self._db_path, timeout=10.0, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()
        if self._db_path != ":memory:":
            self._read_lock = threading.RLock()
            self._read_conn = sqlite3.connect(
                f"{Path(self._db_path).resolve().as_uri()}?mode=ro",
                uri=True,
                timeout=10.0,
                check_same_thread=False,
            )
            self._read_conn.row_factory = sqlite3.Row
            self._read_conn.execute("PRAGMA busy_timeout=10000;")
        else:
            self._read_lock = self._lock
            self._read_conn = self._conn

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            if self._db_path != ":memory:":
                cur.execute("PRAGMA journal_mode=WAL;")
                cur.execute("PRAGMA busy_timeout=10000;")
            cur.executescript(
                """
                CREATE TABLE IF NOT EXISTS tasks (
                    task_id TEXT PRIMARY KEY,
                    feature_id TEXT NOT NULL,
                    tenant_scope TEXT NOT NULL,
                    policy_version TEXT NOT NULL,
                    experiment_arm TEXT NOT NULL,
                    start_ts REAL NOT NULL,
                    end_ts REAL,
                    duration_ms REAL,
                    status TEXT NOT NULL,
                    cache_disposition TEXT NOT NULL,
                    conversation_id TEXT,
                    input_class TEXT,
                    canary_run_id TEXT,
                    due_ts REAL
                );

                CREATE TABLE IF NOT EXISTS spans (
                    event_id TEXT PRIMARY KEY,
                    task_id TEXT NOT NULL,
                    parent_span_id TEXT,
                    attempt_id TEXT,
                    operation TEXT NOT NULL,
                    provider TEXT,
                    model TEXT,
                    start_ms REAL NOT NULL,
                    end_ms REAL NOT NULL,
                    ttfa_ms REAL,
                    server_ttfc_ms REAL,
                    last_visible_ms REAL,
                    visible_output_tokens INTEGER,
                    hidden_reasoning_tokens INTEGER,
                    tool_output_tokens INTEGER,
                    finish_reason TEXT,
                    retry_or_fallback_reason TEXT,
                    metadata_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS usage (
                    event_id TEXT PRIMARY KEY,
                    attempt_id TEXT NOT NULL,
                    task_id TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    provider_request_id TEXT,
                    model_revision TEXT,
                    input_tokens_ordinary INTEGER,
                    input_tokens_cached_read INTEGER,
                    input_tokens_cache_write INTEGER,
                    output_tokens INTEGER,
                    hidden_reasoning_tokens INTEGER,
                    billed_units_json TEXT NOT NULL,
                    cost_usd REAL,
                    currency TEXT NOT NULL,
                    price_version TEXT NOT NULL,
                    usage_completeness TEXT NOT NULL,
                    is_primary_billing INTEGER NOT NULL DEFAULT 1,
                    observed_at REAL
                );

                CREATE TABLE IF NOT EXISTS outcomes (
                    event_id TEXT PRIMARY KEY,
                    task_id TEXT NOT NULL,
                    outcome_definition TEXT NOT NULL,
                    outcome_version TEXT NOT NULL,
                    label_source TEXT NOT NULL,
                    success INTEGER,
                    observed_at REAL NOT NULL,
                    metadata_json TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_tasks_feature_policy
                    ON tasks(feature_id, policy_version, experiment_arm);
                CREATE INDEX IF NOT EXISTS idx_spans_task ON spans(task_id);
                CREATE INDEX IF NOT EXISTS idx_usage_task ON usage(task_id);
                CREATE INDEX IF NOT EXISTS idx_usage_attempt ON usage(attempt_id);
                CREATE INDEX IF NOT EXISTS idx_outcomes_task ON outcomes(task_id);
                """
            )
            # Migrate existing tasks table from older schema before creating canary_run_id index
            task_cols = {
                row["name"]
                for row in cur.execute("PRAGMA table_info(tasks)").fetchall()
            }
            if "canary_run_id" not in task_cols:
                cur.execute("ALTER TABLE tasks ADD COLUMN canary_run_id TEXT")
            if "due_ts" not in task_cols:
                cur.execute("ALTER TABLE tasks ADD COLUMN due_ts REAL")
            usage_cols = {
                row["name"]
                for row in cur.execute("PRAGMA table_info(usage)").fetchall()
            }
            if "observed_at" not in usage_cols:
                cur.execute("ALTER TABLE usage ADD COLUMN observed_at REAL")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_tasks_canary_run ON tasks(canary_run_id)")
            self._conn.commit()

    def close(self) -> None:
        if self._read_conn is not self._conn:
            with self._read_lock:
                self._read_conn.close()
        with self._lock:
            self._conn.close()

    def upsert_task(self, task: TaskRecord, *, commit: bool = True) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO tasks (
                    task_id, feature_id, tenant_scope, policy_version, experiment_arm,
                    start_ts, end_ts, duration_ms, status, cache_disposition,
                    conversation_id, input_class, canary_run_id, due_ts
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(task_id) DO UPDATE SET
                    end_ts = COALESCE(excluded.end_ts, tasks.end_ts),
                    duration_ms = COALESCE(excluded.duration_ms, tasks.duration_ms),
                    status = excluded.status,
                    cache_disposition = excluded.cache_disposition,
                    input_class = COALESCE(excluded.input_class, tasks.input_class),
                    canary_run_id = COALESCE(excluded.canary_run_id, tasks.canary_run_id),
                    due_ts = COALESCE(excluded.due_ts, tasks.due_ts)
                """,
                (
                    task.task_id,
                    task.feature_id,
                    task.tenant_scope,
                    task.policy_version,
                    task.experiment_arm,
                    task.start_ts,
                    task.end_ts,
                    task.duration_ms,
                    task.status.value,
                    task.cache_disposition.value,
                    task.conversation_id,
                    task.input_class,
                    task.canary_run_id,
                    task.due_ts,
                ),
            )
            if commit:
                self._conn.commit()

    def record_span(self, span: SpanRecord, *, commit: bool = True) -> bool:
        """Insert a span/attempt record, deduplicating by event_id."""
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT OR IGNORE INTO spans (
                    event_id, task_id, parent_span_id, attempt_id, operation,
                    provider, model, start_ms, end_ms, ttfa_ms, server_ttfc_ms,
                    last_visible_ms, visible_output_tokens, hidden_reasoning_tokens,
                    tool_output_tokens, finish_reason, retry_or_fallback_reason, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    span.event_id,
                    span.task_id,
                    span.parent_span_id,
                    span.attempt_id,
                    span.operation,
                    span.provider,
                    span.model,
                    span.start_ms,
                    span.end_ms,
                    span.ttfa_ms,
                    span.server_ttfc_ms,
                    span.last_visible_ms,
                    span.visible_output_tokens,
                    span.hidden_reasoning_tokens,
                    span.tool_output_tokens,
                    span.finish_reason,
                    span.retry_or_fallback_reason,
                    json.dumps(span.metadata, sort_keys=True),
                ),
            )
            if commit:
                self._conn.commit()
            return cur.rowcount > 0

    def record_usage(self, usage: UsageRecord, *, is_primary_billing: bool = True, commit: bool = True) -> bool:
        """Insert a usage record, deduplicating by event_id."""
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT OR IGNORE INTO usage (
                    event_id, attempt_id, task_id, provider, model, provider_request_id,
                    model_revision, input_tokens_ordinary, input_tokens_cached_read,
                    input_tokens_cache_write, output_tokens, hidden_reasoning_tokens,
                    billed_units_json, cost_usd, currency, price_version,
                    usage_completeness, is_primary_billing, observed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    usage.event_id,
                    usage.attempt_id,
                    usage.task_id,
                    usage.provider,
                    usage.model,
                    usage.provider_request_id,
                    usage.model_revision,
                    usage.input_tokens_ordinary,
                    usage.input_tokens_cached_read,
                    usage.input_tokens_cache_write,
                    usage.output_tokens,
                    usage.hidden_reasoning_tokens,
                    json.dumps(usage.billed_units, sort_keys=True),
                    usage.cost_usd,
                    usage.currency,
                    usage.price_version,
                    usage.usage_completeness.value,
                    1 if is_primary_billing else 0,
                    usage.observed_at,
                ),
            )
            if commit:
                self._conn.commit()
            return cur.rowcount > 0

    def reconcile_usage(self, usage: UsageRecord) -> None:
        """Replace prior primary billing record for an attempt with reconciled provider usage."""
        with self._lock:
            self._conn.execute(
                "UPDATE usage SET is_primary_billing = 0 WHERE attempt_id = ?",
                (usage.attempt_id,),
            )
            self.record_usage(usage, is_primary_billing=True)

    def record_outcome(self, outcome: OutcomeRecord, *, commit: bool = True) -> bool:
        """Insert an outcome record, deduplicating by event_id."""
        with self._lock:
            success_int = None if outcome.success is None else (1 if outcome.success else 0)
            cur = self._conn.execute(
                """
                INSERT OR IGNORE INTO outcomes (
                    event_id, task_id, outcome_definition, outcome_version,
                    label_source, success, observed_at, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    outcome.event_id,
                    outcome.task_id,
                    outcome.outcome_definition,
                    outcome.outcome_version,
                    outcome.label_source,
                    success_int,
                    outcome.observed_at,
                    json.dumps(outcome.metadata, sort_keys=True),
                ),
            )
            if commit:
                self._conn.commit()
            return cur.rowcount > 0

    def has_outcome(self, event_id: str) -> bool:
        """Return True if an outcome with event_id is persisted in traces.db."""
        with self._read_lock:
            row = self._read_conn.execute(
                "SELECT 1 FROM outcomes WHERE event_id = ? LIMIT 1",
                (event_id,),
            ).fetchone()
        return row is not None

    def write_batch(self, items: list[tuple[str, Any]]) -> int:
        """Write a batch of telemetry events in one transaction, isolating per-item errors."""
        errors = 0
        with self._lock:
            for kind, payload in items:
                try:
                    if kind == "task":
                        self.upsert_task(payload, commit=False)
                    elif kind == "span":
                        self.record_span(payload, commit=False)
                    elif kind == "usage":
                        self.record_usage(payload, commit=False)
                    elif kind == "outcome":
                        self.record_outcome(payload, commit=False)
                except Exception:
                    errors += 1
            self._conn.commit()
        return errors

    def get_task(self, task_id: str) -> TaskRecord | None:
        with self._read_lock:
            r = self._read_conn.execute(
                "SELECT * FROM tasks WHERE task_id = ?",
                (task_id,),
            ).fetchone()
        if r is None:
            return None
        return TaskRecord(
            task_id=r["task_id"],
            feature_id=r["feature_id"],
            tenant_scope=r["tenant_scope"],
            policy_version=r["policy_version"],
            experiment_arm=r["experiment_arm"],
            start_ts=r["start_ts"],
            end_ts=r["end_ts"],
            duration_ms=r["duration_ms"],
            status=TaskStatus(r["status"]),
            cache_disposition=CacheDisposition(r["cache_disposition"]),
            conversation_id=r["conversation_id"],
            input_class=r["input_class"],
            canary_run_id=r["canary_run_id"],
            due_ts=r["due_ts"],
        )

    def get_tasks(
        self,
        feature_id: str | None = None,
        policy_version: str | None = None,
        experiment_arm: str | None = None,
        canary_run_id: str | None = None,
        input_class: str | None = None,
    ) -> list[TaskRecord]:
        clauses: list[str] = []
        params: list[Any] = []
        if feature_id is not None:
            clauses.append("feature_id = ?")
            params.append(feature_id)
        if policy_version is not None:
            clauses.append("policy_version = ?")
            params.append(policy_version)
        if experiment_arm is not None:
            clauses.append("experiment_arm = ?")
            params.append(experiment_arm)
        if canary_run_id is not None:
            clauses.append("canary_run_id = ?")
            params.append(canary_run_id)
        if input_class is not None:
            clauses.append("input_class = ?")
            params.append(input_class)

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._read_lock:
            rows = self._read_conn.execute(f"SELECT * FROM tasks {where} ORDER BY start_ts ASC", params).fetchall()
        return [
            TaskRecord(
                task_id=r["task_id"],
                feature_id=r["feature_id"],
                tenant_scope=r["tenant_scope"],
                policy_version=r["policy_version"],
                experiment_arm=r["experiment_arm"],
                start_ts=r["start_ts"],
                end_ts=r["end_ts"],
                duration_ms=r["duration_ms"],
                status=TaskStatus(r["status"]),
                cache_disposition=CacheDisposition(r["cache_disposition"]),
                conversation_id=r["conversation_id"],
                input_class=r["input_class"],
                canary_run_id=r["canary_run_id"],
                due_ts=r["due_ts"],
            )
            for r in rows
        ]

    def get_spans_for_task(self, task_id: str) -> list[SpanRecord]:
        with self._read_lock:
            rows = self._read_conn.execute(
                "SELECT * FROM spans WHERE task_id = ? ORDER BY start_ms ASC",
                (task_id,),
            ).fetchall()
        return [
            SpanRecord(
                event_id=r["event_id"],
                task_id=r["task_id"],
                parent_span_id=r["parent_span_id"],
                attempt_id=r["attempt_id"],
                operation=r["operation"],
                provider=r["provider"],
                model=r["model"],
                start_ms=r["start_ms"],
                end_ms=r["end_ms"],
                ttfa_ms=r["ttfa_ms"],
                server_ttfc_ms=r["server_ttfc_ms"],
                last_visible_ms=r["last_visible_ms"],
                visible_output_tokens=r["visible_output_tokens"],
                hidden_reasoning_tokens=r["hidden_reasoning_tokens"],
                tool_output_tokens=r["tool_output_tokens"],
                finish_reason=r["finish_reason"],
                retry_or_fallback_reason=r["retry_or_fallback_reason"],
                metadata=json.loads(r["metadata_json"]),
            )
            for r in rows
        ]

    def get_usage_for_task(
        self,
        task_id: str,
        *,
        primary_only: bool = True,
        as_of_ts: float | None = None,
    ) -> list[UsageRecord]:
        with self._read_lock:
            if as_of_ts is not None:
                rows = self._read_conn.execute(
                    """
                    SELECT * FROM usage
                    WHERE task_id = ? AND (observed_at IS NULL OR observed_at <= ?)
                    ORDER BY rowid ASC
                    """,
                    (task_id, as_of_ts),
                ).fetchall()
                if primary_only:
                    # Keep the latest record observed by as_of_ts for each attempt_id
                    by_attempt: dict[str, sqlite3.Row] = {}
                    for r in rows:
                        by_attempt[r["attempt_id"]] = r
                    rows = list(by_attempt.values())
            else:
                sql = "SELECT * FROM usage WHERE task_id = ?"
                if primary_only:
                    sql += " AND is_primary_billing = 1"
                rows = self._read_conn.execute(sql, (task_id,)).fetchall()
        return [
            UsageRecord(
                event_id=r["event_id"],
                attempt_id=r["attempt_id"],
                task_id=r["task_id"],
                provider=r["provider"],
                model=r["model"],
                provider_request_id=r["provider_request_id"],
                model_revision=r["model_revision"],
                input_tokens_ordinary=r["input_tokens_ordinary"],
                input_tokens_cached_read=r["input_tokens_cached_read"],
                input_tokens_cache_write=r["input_tokens_cache_write"],
                output_tokens=r["output_tokens"],
                hidden_reasoning_tokens=r["hidden_reasoning_tokens"],
                billed_units=json.loads(r["billed_units_json"]),
                cost_usd=r["cost_usd"],
                currency=r["currency"],
                price_version=r["price_version"],
                usage_completeness=UsageCompleteness(r["usage_completeness"]),
                observed_at=r["observed_at"],
            )
            for r in rows
        ]

    def get_latest_outcome_for_task(
        self,
        task_id: str,
        *,
        outcome_definition: str | None = None,
        as_of_ts: float | None = None,
    ) -> OutcomeRecord | None:
        clauses = ["task_id = ?"]
        params: list[Any] = [task_id]
        if outcome_definition is not None:
            clauses.append("outcome_definition = ?")
            params.append(outcome_definition)
        if as_of_ts is not None:
            clauses.append("observed_at <= ?")
            params.append(as_of_ts)
        where = " AND ".join(clauses)
        with self._read_lock:
            row = self._read_conn.execute(
                f"SELECT * FROM outcomes WHERE {where} ORDER BY observed_at DESC LIMIT 1",
                params,
            ).fetchone()
        if row is None:
            return None
        return OutcomeRecord(
            event_id=row["event_id"],
            task_id=row["task_id"],
            outcome_definition=row["outcome_definition"],
            outcome_version=row["outcome_version"],
            label_source=row["label_source"],
            success=None if row["success"] is None else bool(row["success"]),
            observed_at=row["observed_at"],
            metadata=json.loads(row["metadata_json"]),
        )


class AsyncTraceRecorder:
    """Asynchronous, failure-isolated event recorder backed by TraceStore.

    Telemetry outages increment dropped_events/error_count and never block or
    fail the application request path.
    """

    def __init__(self, store: TraceStore, max_queue_size: int = 10_000) -> None:
        self._store = store
        self._queue: queue.Queue[tuple[str, Any] | None] = queue.Queue(maxsize=max_queue_size)
        self._stop = threading.Event()
        self._task_cond = threading.Condition()
        self._pending_by_task: dict[str, int] = {}
        self._total_pending: int = 0
        self.dropped_events: int = 0
        self.error_count: int = 0
        self._worker = threading.Thread(target=self._run, name="llm-optimizer-telemetry", daemon=True)
        self._worker.start()

    @property
    def store(self) -> TraceStore:
        return self._store

    def emit_task(self, task: TaskRecord) -> None:
        self._enqueue(("task", task))

    def emit_span(self, span: SpanRecord) -> None:
        self._enqueue(("span", span))

    def emit_usage(self, usage: UsageRecord) -> None:
        self._enqueue(("usage", usage))

    def emit_outcome(self, outcome: OutcomeRecord) -> None:
        self._enqueue(("outcome", outcome))

    def _enqueue(self, item: tuple[str, Any]) -> None:
        task_id = getattr(item[1], "task_id", None)
        with self._task_cond:
            try:
                self._queue.put_nowait(item)
            except queue.Full:
                self.dropped_events += 1
                return
            self._total_pending += 1
            if task_id is not None:
                self._pending_by_task[task_id] = self._pending_by_task.get(task_id, 0) + 1

    def _run(self) -> None:
        while not self._stop.is_set() or not self._queue.empty():
            try:
                first = self._queue.get(timeout=0.05)
            except queue.Empty:
                continue
            if first is None:
                self._queue.task_done()
                break
            batch: list[tuple[str, Any]] = [first]
            stop_after = False
            while len(batch) < 64:
                try:
                    nxt = self._queue.get_nowait()
                except queue.Empty:
                    break
                if nxt is None:
                    self._queue.task_done()
                    stop_after = True
                    break
                batch.append(nxt)
            try:
                if hasattr(self._store, "write_batch"):
                    self.error_count += self._store.write_batch(batch)
                else:
                    for kind, payload in batch:
                        try:
                            if kind == "task":
                                self._store.upsert_task(payload)
                            elif kind == "span":
                                self._store.record_span(payload)
                            elif kind == "usage":
                                self._store.record_usage(payload)
                            elif kind == "outcome":
                                self._store.record_outcome(payload)
                        except Exception:
                            self.error_count += 1
            except Exception:
                self.error_count += len(batch)
            finally:
                with self._task_cond:
                    for _, payload in batch:
                        self._queue.task_done()
                        self._total_pending = max(0, self._total_pending - 1)
                        task_id = getattr(payload, "task_id", None)
                        if task_id is not None:
                            rem = self._pending_by_task.get(task_id, 0) - 1
                            if rem <= 0:
                                self._pending_by_task.pop(task_id, None)
                            else:
                                self._pending_by_task[task_id] = rem
                    self._task_cond.notify_all()
            if stop_after:
                break

    def wait_for_task(self, task_id: str, timeout: float = 5.0) -> bool:
        """Wait until all currently queued telemetry events for task_id are written."""
        deadline = time.monotonic() + timeout
        with self._task_cond:
            while self._pending_by_task.get(task_id, 0) > 0:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._task_cond.wait(timeout=remaining)
            return True

    def flush(self, timeout: float = 5.0) -> None:
        """Wait until all currently queued telemetry events are written."""
        deadline = time.monotonic() + timeout
        with self._task_cond:
            while self._total_pending > 0:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return
                self._task_cond.wait(timeout=remaining)

    def close(self) -> None:
        self.flush()
        self._stop.set()
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        self._worker.join(timeout=2.0)

"""Bounded in-memory metrics, route templating, and safe JSON request logging."""

from __future__ import annotations

import json
import sys
import threading
import time
from collections import deque
from datetime import datetime, timezone
from typing import Any, TextIO

_LOG_LOCK = threading.Lock()


def route_template(path: str) -> str:
    """Normalize a URL path to a safe route template without ticket IDs or query strings."""
    clean = path.split("?", 1)[0]
    if clean in ("/", "/index.html"):
        return "/"
    if clean == "/healthz":
        return "/healthz"
    if clean == "/metrics":
        return "/metrics"
    if clean == "/api/tickets":
        return "/api/tickets"
    parts = [p for p in clean.split("/") if p]
    if len(parts) == 3 and parts[0] == "api" and parts[1] == "tickets":
        return "/api/tickets/{id}"
    if len(parts) == 4 and parts[0] == "api" and parts[1] == "tickets" and parts[3] in ("review", "reconcile"):
        return f"/api/tickets/{{id}}/{parts[3]}"
    return "/unknown"


def emit_request_log(
    *,
    request_id: str,
    method: str,
    path: str,
    status: int,
    duration_ms: float,
    stream: TextIO | None = None,
) -> str:
    """Emit one structured JSON log line to stderr without bodies, tokens, headers, or customer text."""
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
    record = {
        "ts": ts,
        "request_id": request_id,
        "method": method,
        "route": route_template(path),
        "status": int(status),
        "duration_ms": round(float(duration_ms), 2),
    }
    line = json.dumps(record, separators=(",", ":"))
    target = sys.stderr if stream is None else stream
    with _LOG_LOCK:
        target.write(line + "\n")
        target.flush()
    return line


class MetricsRegistry:
    """Thread-safe bounded in-memory request metrics."""

    def __init__(self, *, max_latency_samples: int = 500) -> None:
        self._lock = threading.Lock()
        self._started_monotonic = time.monotonic()
        self._status_classes: dict[str, int] = {"2xx": 0, "3xx": 0, "4xx": 0, "5xx": 0}
        self._count_503: int = 0
        self._latencies_ms: deque[float] = deque(maxlen=max(1, int(max_latency_samples)))

    def record(self, status: int, duration_ms: float) -> None:
        code = int(status)
        cls_key = f"{code // 100}xx"
        with self._lock:
            if cls_key in self._status_classes:
                self._status_classes[cls_key] += 1
            if code == 503:
                self._count_503 += 1
            self._latencies_ms.append(float(duration_ms))

    def snapshot(
        self,
        *,
        outbox_pending: int,
        outbox_dead: int,
        spend_today_usd: float | None,
        daily_spend_cap_usd: float | None,
    ) -> dict[str, Any]:
        with self._lock:
            counts = dict(self._status_classes)
            c503 = self._count_503
            samples = sorted(self._latencies_ms)
            uptime_s = round(time.monotonic() - self._started_monotonic, 3)

        p95: float | None = None
        if samples:
            idx = min(len(samples) - 1, int(round(0.95 * (len(samples) - 1))))
            p95 = round(samples[idx], 2)

        return {
            "requests_by_status_class": counts,
            "p95_latency_ms": p95,
            "count_503": c503,
            "outbox_pending": int(outbox_pending),
            "outbox_dead": int(outbox_dead),
            "spend_today_usd": spend_today_usd,
            "daily_spend_cap_usd": daily_spend_cap_usd,
            "uptime_seconds": uptime_s,
        }

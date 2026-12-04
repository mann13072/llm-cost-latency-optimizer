"""Shared per-provider concurrency limits and feature-level fallback spend ceilings."""

from __future__ import annotations

import threading
from contextlib import contextmanager
from typing import Iterator

from llm_optimizer.adapters.base import ProviderError
from llm_optimizer.models import OutageBehavior


class DeferredExecutionError(Exception):
    """Raised when a batch feature defers execution due to outage guardrails."""

    def __init__(self, message: str, *, reason: str) -> None:
        super().__init__(message)
        self.reason = reason


class ExecutionGuardrails:
    """Process-shared outage protection across concurrent tasks.

    Enforces:
    - Per-provider maximum concurrent in-flight requests.
    - Feature-level cumulative fallback spend ceiling.
    - Feature-specific outage behavior (defer for batch vs recoverable error for interactive).
    """

    def __init__(
        self,
        *,
        provider_max_concurrency: dict[str, int] | None = None,
        feature_fallback_spend_ceiling_usd: dict[str, float] | None = None,
        feature_outage_behavior: dict[str, OutageBehavior] | None = None,
    ) -> None:
        self._semaphores: dict[str, threading.BoundedSemaphore] = {
            prov: threading.BoundedSemaphore(max(1, limit))
            for prov, limit in (provider_max_concurrency or {}).items()
        }
        self._fallback_ceilings: dict[str, float] = dict(feature_fallback_spend_ceiling_usd or {})
        self._outage_behaviors: dict[str, OutageBehavior] = dict(feature_outage_behavior or {})
        self._fallback_spend: dict[str, float] = {}
        self._fallback_reserved: dict[str, float] = {}
        self._lock = threading.Lock()

    def get_fallback_spend(self, feature_id: str) -> float:
        with self._lock:
            return self._fallback_spend.get(feature_id, 0.0)

    def get_fallback_committed(self, feature_id: str) -> float:
        """Return actual spend plus currently reserved in-flight fallback budget."""
        with self._lock:
            return self._fallback_spend.get(feature_id, 0.0) + self._fallback_reserved.get(feature_id, 0.0)

    def reset_fallback_spend(self, feature_id: str | None = None) -> None:
        with self._lock:
            if feature_id is None:
                self._fallback_spend.clear()
                self._fallback_reserved.clear()
            else:
                self._fallback_spend[feature_id] = 0.0
                self._fallback_reserved[feature_id] = 0.0

    def record_fallback_spend(self, feature_id: str, cost_usd: float | None) -> float:
        if cost_usd is None or cost_usd <= 0:
            return self.get_fallback_spend(feature_id)
        with self._lock:
            updated = self._fallback_spend.get(feature_id, 0.0) + cost_usd
            self._fallback_spend[feature_id] = updated
            return updated

    def reserve_fallback_budget(self, feature_id: str, estimated_cost_usd: float) -> float:
        """Atomically check and reserve fallback budget before dispatching a fallback call.

        Prevents concurrent requests from racing past the feature fallback spend ceiling.
        """
        ceiling = self._fallback_ceilings.get(feature_id)
        if ceiling is None:
            return 0.0
        reserve = max(0.0, estimated_cost_usd)
        with self._lock:
            committed = self._fallback_spend.get(feature_id, 0.0) + self._fallback_reserved.get(feature_id, 0.0)
            if committed >= ceiling or (reserve > 0 and committed + reserve > ceiling + 1e-12):
                msg = (
                    f"Feature '{feature_id}' reached fallback spend ceiling "
                    f"(committed=${committed:.6f}, requested=${reserve:.6f}, ceiling=${ceiling:.6f})."
                )
                behavior = self._outage_behaviors.get(feature_id, OutageBehavior.RECOVERABLE_ERROR)
                if behavior == OutageBehavior.DEFER:
                    raise DeferredExecutionError(msg, reason="fallback_spend_ceiling")
                raise ProviderError(msg, error_type="fallback_budget_exhausted", retryable=False)
            self._fallback_reserved[feature_id] = self._fallback_reserved.get(feature_id, 0.0) + reserve
            return reserve

    def reconcile_fallback_reservation(
        self,
        feature_id: str,
        reserved_usd: float,
        actual_cost_usd: float | None,
    ) -> float:
        """Release a pre-dispatch reservation and record actual spend (or retain estimate if unknown)."""
        with self._lock:
            cur_res = self._fallback_reserved.get(feature_id, 0.0)
            self._fallback_reserved[feature_id] = max(0.0, cur_res - max(0.0, reserved_usd))
            charge = actual_cost_usd if actual_cost_usd is not None else max(0.0, reserved_usd)
            updated = self._fallback_spend.get(feature_id, 0.0) + max(0.0, charge)
            self._fallback_spend[feature_id] = updated
            return updated

    def check_fallback_budget(self, feature_id: str) -> None:
        """Raise DeferredExecutionError or ProviderError if feature fallback ceiling is reached."""
        ceiling = self._fallback_ceilings.get(feature_id)
        if ceiling is None:
            return
        committed = self.get_fallback_committed(feature_id)
        if committed >= ceiling:
            msg = (
                f"Feature '{feature_id}' reached fallback spend ceiling "
                f"(${committed:.6f} >= ${ceiling:.6f})."
            )
            behavior = self._outage_behaviors.get(feature_id, OutageBehavior.RECOVERABLE_ERROR)
            if behavior == OutageBehavior.DEFER:
                raise DeferredExecutionError(msg, reason="fallback_spend_ceiling")
            raise ProviderError(msg, error_type="fallback_budget_exhausted", retryable=False)

    @contextmanager
    def acquire_provider_slot(
        self,
        provider: str,
        *,
        feature_id: str,
        timeout_s: float = 0.0,
    ) -> Iterator[None]:
        """Acquire a per-provider concurrency slot or apply the feature's outage behavior."""
        sem = self._semaphores.get(provider)
        if sem is None:
            yield
            return

        acquired = sem.acquire(blocking=timeout_s > 0, timeout=timeout_s) if timeout_s > 0 else sem.acquire(blocking=False)
        if not acquired:
            msg = f"Provider '{provider}' concurrency limit reached for feature '{feature_id}'."
            behavior = self._outage_behaviors.get(feature_id, OutageBehavior.RECOVERABLE_ERROR)
            if behavior == OutageBehavior.DEFER:
                raise DeferredExecutionError(msg, reason="provider_concurrency_limit")
            raise ProviderError(msg, error_type="concurrency_limited", retryable=False)

        try:
            yield
        finally:
            sem.release()

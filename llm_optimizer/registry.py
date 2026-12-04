"""Versioned policy registry with capability checks, canary management, and rollback."""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any

from llm_optimizer.models import (
    CachePermissions,
    CanaryAcceptanceCriteria,
    CanaryConfig,
    CriticalClassConstraint,
    FallbackRule,
    FeaturePolicy,
    LatencyMetric,
    ProviderCapabilities,
    RoutingRule,
)


class PolicyCompatibilityError(ValueError):
    """Raised when a policy requires capabilities unsupported by its provider adapter."""


def validate_policy_capabilities(
    policy: FeaturePolicy,
    capabilities: ProviderCapabilities,
) -> None:
    """Reject incompatible policies before rollout."""
    if policy.requires_streaming and not capabilities.streaming:
        raise PolicyCompatibilityError(
            f"Policy '{policy.policy_version}' requires streaming, "
            f"which provider '{policy.provider}' does not support."
        )
    if policy.requires_tool_calls and not capabilities.tool_calls:
        raise PolicyCompatibilityError(
            f"Policy '{policy.policy_version}' requires tool calls, "
            f"which provider '{policy.provider}' does not support."
        )


def _policy_to_json(policy: FeaturePolicy) -> str:
    payload = {
        "feature_id": policy.feature_id,
        "policy_version": policy.policy_version,
        "provider": policy.provider,
        "model": policy.model,
        "prompt_version": policy.prompt_version,
        "tool_version": policy.tool_version,
        "cache_permissions": {
            "native_prefix_cache": policy.cache_permissions.native_prefix_cache,
            "exact_response_cache": policy.cache_permissions.exact_response_cache,
            "exact_cache_ttl_seconds": policy.cache_permissions.exact_cache_ttl_seconds,
        },
        "max_output_tokens": policy.max_output_tokens,
        "deadline_ms": policy.deadline_ms,
        "retry_budget": policy.retry_budget,
        "parameters": policy.parameters,
        "fallback_rules": [
            {
                "provider": r.provider,
                "model": r.model,
                "prompt_version": r.prompt_version,
                "on_errors": list(r.on_errors),
            }
            for r in policy.fallback_rules
        ],
        "requires_streaming": policy.requires_streaming,
        "requires_tool_calls": policy.requires_tool_calls,
        "price_version": policy.price_version,
        "description": policy.description,
    }
    return json.dumps(payload, sort_keys=True)


def _policy_from_json(raw: str) -> FeaturePolicy:
    d: dict[str, Any] = json.loads(raw)
    cp = d.get("cache_permissions") or {}
    return FeaturePolicy(
        feature_id=d["feature_id"],
        policy_version=d["policy_version"],
        provider=d["provider"],
        model=d["model"],
        prompt_version=d["prompt_version"],
        tool_version=d.get("tool_version", "none"),
        cache_permissions=CachePermissions(
            native_prefix_cache=bool(cp.get("native_prefix_cache", False)),
            exact_response_cache=bool(cp.get("exact_response_cache", False)),
            exact_cache_ttl_seconds=int(cp.get("exact_cache_ttl_seconds", 3600)),
        ),
        max_output_tokens=int(d.get("max_output_tokens", 512)),
        deadline_ms=int(d.get("deadline_ms", 10_000)),
        retry_budget=int(d.get("retry_budget", 1)),
        parameters=dict(d.get("parameters") or {}),
        fallback_rules=tuple(
            FallbackRule(
                provider=r["provider"],
                model=r["model"],
                prompt_version=r.get("prompt_version"),
                on_errors=tuple(r.get("on_errors") or ("timeout", "rate_limit", "server_error")),
            )
            for r in d.get("fallback_rules") or []
        ),
        requires_streaming=bool(d.get("requires_streaming", False)),
        requires_tool_calls=bool(d.get("requires_tool_calls", False)),
        price_version=d.get("price_version", "v1"),
        description=d.get("description", ""),
    )


class PolicyRegistry:
    """SQLite-backed versioned policy and canary registry."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self._db_path, timeout=10.0, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            if self._db_path != ":memory:":
                self._conn.execute("PRAGMA journal_mode=WAL;")
                self._conn.execute("PRAGMA busy_timeout=10000;")
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS policies (
                    feature_id TEXT NOT NULL,
                    policy_version TEXT NOT NULL,
                    policy_json TEXT NOT NULL,
                    PRIMARY KEY (feature_id, policy_version)
                );

                CREATE TABLE IF NOT EXISTS feature_state (
                    feature_id TEXT PRIMARY KEY,
                    active_policy_version TEXT NOT NULL,
                    previous_approved_version TEXT
                );

                CREATE TABLE IF NOT EXISTS routing_rules (
                    feature_id TEXT PRIMARY KEY,
                    rules_json TEXT NOT NULL
                );
                """
            )
            # Migrate legacy canaries table (where feature_id was PRIMARY KEY) if present
            cols = {
                row["name"]
                for row in self._conn.execute("PRAGMA table_info(canaries)").fetchall()
            }
            if cols and "canary_run_id" not in cols:
                self._conn.executescript(
                    """
                    ALTER TABLE canaries RENAME TO canaries_legacy;
                    CREATE TABLE canaries (
                        canary_run_id TEXT PRIMARY KEY,
                        feature_id TEXT NOT NULL,
                        control_policy_version TEXT NOT NULL,
                        candidate_policy_version TEXT NOT NULL,
                        candidate_traffic_pct REAL NOT NULL,
                        criteria_json TEXT NOT NULL,
                        outcome_definition TEXT NOT NULL,
                        assignment_unit TEXT NOT NULL,
                        maturity_window_seconds REAL NOT NULL,
                        eligible_signals_json TEXT NOT NULL,
                        active INTEGER NOT NULL
                    );
                    INSERT INTO canaries (
                        canary_run_id, feature_id, control_policy_version, candidate_policy_version,
                        candidate_traffic_pct, criteria_json, outcome_definition,
                        assignment_unit, maturity_window_seconds, eligible_signals_json, active
                    )
                    SELECT
                        'legacy_' || feature_id, feature_id, control_policy_version, candidate_policy_version,
                        candidate_traffic_pct, criteria_json, 'default_outcome',
                        'task', 0.0, '{}', active
                    FROM canaries_legacy;
                    DROP TABLE canaries_legacy;
                    """
                )
            elif not cols:
                self._conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS canaries (
                        canary_run_id TEXT PRIMARY KEY,
                        feature_id TEXT NOT NULL,
                        control_policy_version TEXT NOT NULL,
                        candidate_policy_version TEXT NOT NULL,
                        candidate_traffic_pct REAL NOT NULL,
                        criteria_json TEXT NOT NULL,
                        outcome_definition TEXT NOT NULL,
                        assignment_unit TEXT NOT NULL,
                        maturity_window_seconds REAL NOT NULL,
                        eligible_signals_json TEXT NOT NULL,
                        active INTEGER NOT NULL
                    );
                    """
                )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def register_policy(
        self,
        policy: FeaturePolicy,
        *,
        capabilities: ProviderCapabilities | None = None,
        activate: bool = False,
    ) -> None:
        """Store a versioned policy; optionally validate capabilities and activate it."""
        if capabilities is not None:
            validate_policy_capabilities(policy, capabilities)
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO policies (feature_id, policy_version, policy_json)
                VALUES (?, ?, ?)
                """,
                (policy.feature_id, policy.policy_version, _policy_to_json(policy)),
            )
            if activate:
                row = self._conn.execute(
                    "SELECT active_policy_version FROM feature_state WHERE feature_id = ?",
                    (policy.feature_id,),
                ).fetchone()
                prev = row["active_policy_version"] if row and row["active_policy_version"] != policy.policy_version else None
                self._conn.execute(
                    """
                    INSERT INTO feature_state (feature_id, active_policy_version, previous_approved_version)
                    VALUES (?, ?, ?)
                    ON CONFLICT(feature_id) DO UPDATE SET
                        previous_approved_version = COALESCE(?, feature_state.previous_approved_version),
                        active_policy_version = excluded.active_policy_version
                    """,
                    (policy.feature_id, policy.policy_version, prev, prev),
                )
            self._conn.commit()

    def get_policy(self, feature_id: str, policy_version: str) -> FeaturePolicy:
        with self._lock:
            row = self._conn.execute(
                "SELECT policy_json FROM policies WHERE feature_id = ? AND policy_version = ?",
                (feature_id, policy_version),
            ).fetchone()
        if row is None:
            raise KeyError(f"Policy not found: {feature_id}@{policy_version}")
        return _policy_from_json(row["policy_json"])

    def get_active_policy(self, feature_id: str) -> FeaturePolicy:
        with self._lock:
            row = self._conn.execute(
                "SELECT active_policy_version FROM feature_state WHERE feature_id = ?",
                (feature_id,),
            ).fetchone()
        if row is None:
            raise KeyError(f"No active policy for feature '{feature_id}'")
        return self.get_policy(feature_id, row["active_policy_version"])

    def get_previous_approved_version(self, feature_id: str) -> str | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT previous_approved_version FROM feature_state WHERE feature_id = ?",
                (feature_id,),
            ).fetchone()
        return row["previous_approved_version"] if row else None

    def start_canary(
        self,
        config: CanaryConfig,
        *,
        candidate_capabilities: ProviderCapabilities | None = None,
    ) -> None:
        """Start a live canary for a feature after verifying both policies exist."""
        self.get_policy(config.feature_id, config.control_policy_version)
        candidate = self.get_policy(config.feature_id, config.candidate_policy_version)
        if candidate_capabilities is not None:
            validate_policy_capabilities(candidate, candidate_capabilities)
        if not (0.0 <= config.candidate_traffic_pct <= 100.0):
            raise ValueError("candidate_traffic_pct must be between 0 and 100.")
        criteria_json = json.dumps(
            {
                "max_quality_loss": config.criteria.max_quality_loss,
                "p95_latency_budget_ms": config.criteria.p95_latency_budget_ms,
                "min_savings_pct": config.criteria.min_savings_pct,
                "min_samples_per_arm": config.criteria.min_samples_per_arm,
                "min_outcome_coverage": config.criteria.min_outcome_coverage,
                "min_cost_coverage": config.criteria.min_cost_coverage,
                "quality_confidence_z": config.criteria.quality_confidence_z,
                "latency_metric": config.criteria.latency_metric.value,
                "max_stream_interruption_rate": config.criteria.max_stream_interruption_rate,
                "min_deadline_completion_rate": config.criteria.min_deadline_completion_rate,
                "missing_cost_upper_bound_usd": config.criteria.missing_cost_upper_bound_usd,
                "critical_classes": [
                    {
                        "input_class": cc.input_class,
                        "max_quality_loss": cc.max_quality_loss,
                        "min_samples_per_arm": cc.min_samples_per_arm,
                    }
                    for cc in config.criteria.critical_classes
                ],
            },
            sort_keys=True,
        )
        with self._lock:
            if config.active:
                self._conn.execute(
                    "UPDATE canaries SET active = 0 WHERE feature_id = ?",
                    (config.feature_id,),
                )
            self._conn.execute(
                """
                INSERT OR REPLACE INTO canaries (
                    canary_run_id, feature_id, control_policy_version, candidate_policy_version,
                    candidate_traffic_pct, criteria_json, outcome_definition,
                    assignment_unit, maturity_window_seconds, eligible_signals_json, active
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    config.canary_run_id,
                    config.feature_id,
                    config.control_policy_version,
                    config.candidate_policy_version,
                    config.candidate_traffic_pct,
                    criteria_json,
                    config.outcome_definition,
                    config.assignment_unit,
                    config.maturity_window_seconds,
                    json.dumps(config.eligible_signals, sort_keys=True),
                    1 if config.active else 0,
                ),
            )
            self._conn.commit()

    def _row_to_canary(self, row: sqlite3.Row) -> CanaryConfig:
        c = json.loads(row["criteria_json"])
        return CanaryConfig(
            feature_id=row["feature_id"],
            control_policy_version=row["control_policy_version"],
            candidate_policy_version=row["candidate_policy_version"],
            candidate_traffic_pct=float(row["candidate_traffic_pct"]),
            criteria=CanaryAcceptanceCriteria(
                max_quality_loss=float(c["max_quality_loss"]),
                p95_latency_budget_ms=float(c["p95_latency_budget_ms"]),
                min_savings_pct=float(c["min_savings_pct"]),
                min_samples_per_arm=int(c["min_samples_per_arm"]),
                min_outcome_coverage=float(c["min_outcome_coverage"]),
                min_cost_coverage=float(c["min_cost_coverage"]),
                quality_confidence_z=float(c.get("quality_confidence_z", 1.6448536269514722)),
                latency_metric=LatencyMetric(c.get("latency_metric", LatencyMetric.TOTAL_TASK_P95.value)),
                max_stream_interruption_rate=c.get("max_stream_interruption_rate"),
                min_deadline_completion_rate=c.get("min_deadline_completion_rate"),
                missing_cost_upper_bound_usd=c.get("missing_cost_upper_bound_usd"),
                critical_classes=tuple(
                    CriticalClassConstraint(
                        input_class=cc["input_class"],
                        max_quality_loss=float(cc["max_quality_loss"]),
                        min_samples_per_arm=int(cc["min_samples_per_arm"]),
                    )
                    for cc in c.get("critical_classes") or []
                ),
            ),
            active=bool(row["active"]),
            canary_run_id=row["canary_run_id"],
            outcome_definition=row["outcome_definition"],
            assignment_unit=row["assignment_unit"],
            maturity_window_seconds=float(row["maturity_window_seconds"]),
            eligible_signals=json.loads(row["eligible_signals_json"]),
        )

    def get_active_canary(self, feature_id: str) -> CanaryConfig | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM canaries WHERE feature_id = ? AND active = 1",
                (feature_id,),
            ).fetchone()
        return self._row_to_canary(row) if row is not None else None

    def get_canary_run(self, canary_run_id: str) -> CanaryConfig | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM canaries WHERE canary_run_id = ?",
                (canary_run_id,),
            ).fetchone()
        return self._row_to_canary(row) if row is not None else None

    def set_routing_rules(self, feature_id: str, rules: list[RoutingRule]) -> None:
        """Store ordered pre-inference routing rules for a feature."""
        for rule in rules:
            self.get_policy(feature_id, rule.policy_version)
        payload = [
            {
                "rule_id": r.rule_id,
                "match_signals": r.match_signals,
                "policy_version": r.policy_version,
                "description": r.description,
            }
            for r in rules
        ]
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO routing_rules (feature_id, rules_json) VALUES (?, ?)",
                (feature_id, json.dumps(payload, sort_keys=True)),
            )
            self._conn.commit()

    def get_routing_rules(self, feature_id: str) -> tuple[RoutingRule, ...]:
        with self._lock:
            row = self._conn.execute(
                "SELECT rules_json FROM routing_rules WHERE feature_id = ?",
                (feature_id,),
            ).fetchone()
        if row is None:
            return ()
        return tuple(
            RoutingRule(
                rule_id=item["rule_id"],
                match_signals=dict(item["match_signals"]),
                policy_version=item["policy_version"],
                description=item.get("description", ""),
            )
            for item in json.loads(row["rules_json"])
        )

    def promote_canary(
        self,
        feature_id: str,
        *,
        expected_run_id: str | None = None,
    ) -> FeaturePolicy:
        """Promote the active canary candidate atomically, verifying run ID and traffic scope.

        - If expected_run_id is provided and does not match the active run, raises ValueError.
        - If the canary targeted a subset (eligible_signals is non-empty), updates only a
          routing rule for that subset and leaves the feature-wide default policy unchanged.
        - Otherwise promotes candidate_policy_version as the feature-wide active policy.
        """
        with self._lock:
            canary = self.get_active_canary(feature_id)
            if canary is None:
                raise ValueError(f"No active canary for feature '{feature_id}'")
            if expected_run_id is not None and canary.canary_run_id != expected_run_id:
                raise ValueError(
                    f"Stale canary decision: expected run '{expected_run_id}', "
                    f"but active run for '{feature_id}' is '{canary.canary_run_id}'."
                )
            candidate = self.get_policy(feature_id, canary.candidate_policy_version)

            if canary.eligible_signals:
                existing = [
                    r for r in self.get_routing_rules(feature_id)
                    if r.match_signals != canary.eligible_signals
                ]
                rule_id = f"promoted_{canary.canary_run_id}"
                existing.append(
                    RoutingRule(
                        rule_id=rule_id,
                        match_signals=dict(canary.eligible_signals),
                        policy_version=candidate.policy_version,
                        description=f"Promoted from canary run {canary.canary_run_id}",
                    )
                )
                payload = [
                    {
                        "rule_id": r.rule_id,
                        "match_signals": r.match_signals,
                        "policy_version": r.policy_version,
                        "description": r.description,
                    }
                    for r in existing
                ]
                self._conn.execute(
                    "INSERT OR REPLACE INTO routing_rules (feature_id, rules_json) VALUES (?, ?)",
                    (feature_id, json.dumps(payload, sort_keys=True)),
                )
            else:
                self._conn.execute(
                    """
                    INSERT INTO feature_state (feature_id, active_policy_version, previous_approved_version)
                    VALUES (?, ?, ?)
                    ON CONFLICT(feature_id) DO UPDATE SET
                        previous_approved_version = feature_state.active_policy_version,
                        active_policy_version = excluded.active_policy_version
                    """,
                    (feature_id, candidate.policy_version, canary.control_policy_version),
                )

            self._conn.execute(
                "UPDATE canaries SET active = 0 WHERE canary_run_id = ?",
                (canary.canary_run_id,),
            )
            self._conn.commit()
        return candidate

    def reject_canary(
        self,
        feature_id: str,
        *,
        expected_run_id: str | None = None,
    ) -> FeaturePolicy:
        """Stop an active canary without reverting the already-approved active policy."""
        with self._lock:
            canary = self.get_active_canary(feature_id)
            if canary is None:
                raise ValueError(f"No active canary for feature '{feature_id}'")
            if expected_run_id is not None and canary.canary_run_id != expected_run_id:
                raise ValueError(
                    f"Stale canary rejection: expected run '{expected_run_id}', "
                    f"but active run for '{feature_id}' is '{canary.canary_run_id}'."
                )
            self._conn.execute(
                "UPDATE canaries SET active = 0 WHERE canary_run_id = ?",
                (canary.canary_run_id,),
            )
            self._conn.commit()
            return self.get_active_policy(feature_id)

    def rollback(self, feature_id: str) -> FeaturePolicy:
        """Stop any active canary and restore the previous approved policy version."""
        with self._lock:
            self._conn.execute("UPDATE canaries SET active = 0 WHERE feature_id = ?", (feature_id,))
            row = self._conn.execute(
                "SELECT active_policy_version, previous_approved_version FROM feature_state WHERE feature_id = ?",
                (feature_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"No state found for feature '{feature_id}'")
            prev = row["previous_approved_version"]
            if prev is None:
                # No prior version to switch to; keep current active version
                self._conn.commit()
                return self.get_policy(feature_id, row["active_policy_version"])
            self._conn.execute(
                """
                UPDATE feature_state
                SET active_policy_version = ?, previous_approved_version = ?
                WHERE feature_id = ?
                """,
                (prev, row["active_policy_version"], feature_id),
            )
            self._conn.commit()
            return self.get_policy(feature_id, prev)

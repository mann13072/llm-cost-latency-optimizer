"""Policy selector with sticky canary assignment and process-local fallback."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Callable

from llm_optimizer.models import CanaryConfig, FeaturePolicy
from llm_optimizer.registry import PolicyRegistry


@dataclass(frozen=True)
class SelectedPolicy:
    """Pinned policy decision for a single task."""

    policy: FeaturePolicy
    experiment_arm: str  # "baseline", "control", "candidate", "routed", or "fallback_local"
    from_local_fallback: bool = False
    canary_run_id: str | None = None
    matched_routing_rule_id: str | None = None


def _signals_match(required: dict, actual: dict | None) -> bool:
    if not required:
        return True
    if not actual:
        return False
    return all(actual.get(k) == v for k, v in required.items())


class PolicySelector:
    """Selects and pins a feature policy per task.

    Supports pre-inference routing rules, run-scoped sticky canary assignment,
    and a process-local approved fallback copy when the registry is unavailable.
    """

    def __init__(
        self,
        registry: PolicyRegistry | None,
        default_policies: dict[str, FeaturePolicy],
        pre_inference_router: Callable[[str, dict, FeaturePolicy], FeaturePolicy] | None = None,
    ) -> None:
        self._registry = registry
        self._local_approved: dict[str, FeaturePolicy] = dict(default_policies)
        self._pre_inference_router = pre_inference_router

    def select(
        self,
        feature_id: str,
        *,
        task_id: str,
        conversation_id: str | None = None,
        request_signals: dict | None = None,
    ) -> SelectedPolicy:
        """Select a policy and experiment arm, pinning it for the task."""
        canary: CanaryConfig | None = None
        policy: FeaturePolicy | None = None
        arm = "baseline"
        from_local = False
        canary_run_id: str | None = None
        matched_rule_id: str | None = None

        if self._registry is not None:
            try:
                active = self._registry.get_active_policy(feature_id)
                self._local_approved[feature_id] = active

                # 1. Pre-inference routing rules take precedence (e.g., pin urgent traffic to baseline)
                for rule in self._registry.get_routing_rules(feature_id):
                    if _signals_match(rule.match_signals, request_signals):
                        policy = self._registry.get_policy(feature_id, rule.policy_version)
                        arm = f"routed:{rule.rule_id}"
                        matched_rule_id = rule.rule_id
                        break

                # 2. Otherwise check active canary if request signals match canary eligibility
                if policy is None:
                    canary = self._registry.get_active_canary(feature_id)
                    if canary is not None and canary.active and _signals_match(canary.eligible_signals, request_signals):
                        sticky_key = (
                            (conversation_id or task_id)
                            if canary.assignment_unit == "conversation"
                            else task_id
                        )
                        bucket = self._bucket_0_to_100(f"{canary.canary_run_id}:{feature_id}:{sticky_key}")
                        canary_run_id = canary.canary_run_id
                        if bucket < canary.candidate_traffic_pct:
                            policy = self._registry.get_policy(feature_id, canary.candidate_policy_version)
                            arm = "candidate"
                        else:
                            policy = self._registry.get_policy(feature_id, canary.control_policy_version)
                            arm = "control"
                    else:
                        policy = active
                        arm = "baseline"
            except Exception:
                policy = self._local_approved.get(feature_id)
                arm = "fallback_local"
                from_local = True
        else:
            policy = self._local_approved.get(feature_id)
            arm = "baseline"

        if policy is None:
            raise KeyError(f"No policy available in registry or local cache for feature '{feature_id}'")

        if self._pre_inference_router is not None and request_signals is not None:
            policy = self._pre_inference_router(feature_id, request_signals, policy)

        return SelectedPolicy(
            policy=policy,
            experiment_arm=arm,
            from_local_fallback=from_local,
            canary_run_id=canary_run_id,
            matched_routing_rule_id=matched_rule_id,
        )

    @staticmethod
    def _bucket_0_to_100(key: str) -> float:
        digest = hashlib.sha256(key.encode("utf-8")).digest()
        val = int.from_bytes(digest[:8], "big")
        return (val / float(1 << 64)) * 100.0

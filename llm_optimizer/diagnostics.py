"""Cohort metrics, bottleneck diagnosis, and live canary evaluation."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from llm_optimizer.accounting import compute_critical_path_ms
from llm_optimizer.models import (
    CacheDisposition,
    CanaryAcceptanceCriteria,
    CanaryConfig,
    CanaryDecision,
    CanaryVerdict,
    LatencyMetric,
    TaskStatus,
    UsageCompleteness,
)
from llm_optimizer.store import TraceStore


@dataclass(frozen=True)
class DistributionStats:
    """Distribution summary reporting sample count, median, p95, and p99 when supported."""

    sample_count: int
    p50: float | None
    p95: float | None
    p99: float | None  # Only populated when sample_count >= 100


def compute_distribution(values: list[float]) -> DistributionStats:
    n = len(values)
    if n == 0:
        return DistributionStats(sample_count=0, p50=None, p95=None, p99=None)
    ordered = sorted(values)

    def _pct(p: float) -> float:
        if n == 1:
            return round(ordered[0], 3)
        rank = (p / 100.0) * (n - 1)
        lo = math.floor(rank)
        hi = math.ceil(rank)
        if lo == hi:
            return round(ordered[lo], 3)
        weight = rank - lo
        return round(ordered[lo] * (1.0 - weight) + ordered[hi] * weight, 3)

    return DistributionStats(
        sample_count=n,
        p50=_pct(50.0),
        p95=_pct(95.0),
        p99=_pct(99.0) if n >= 100 else None,
    )


@dataclass(frozen=True)
class BottleneckFinding:
    """Diagnosed bottleneck with supporting measurements and first recommended experiment."""

    symptom: str
    evidence: str
    first_experiment: str


@dataclass(frozen=True)
class CohortMetrics:
    """Aggregated cost, quality, latency, and coverage metrics for one feature/policy cohort."""

    feature_id: str
    policy_version: str
    experiment_arm: str | None
    task_count: int
    completed_tasks: int
    error_tasks: int
    labeled_outcomes: int
    pending_outcomes: int
    successful_tasks: int
    outcome_coverage: float
    success_rate: float | None
    cost_complete_tasks: int
    cost_coverage: float
    total_cost_usd: float
    cost_per_successful_task_usd: float | None
    avg_attempts_per_task: float
    retry_spend_usd: float
    retry_spend_fraction: float
    exact_cache_hits: int
    exact_cache_hit_rate: float
    cached_input_fraction: float | None
    total_task_ms: DistributionStats
    critical_path_ms: DistributionStats
    ttfa_ms: DistributionStats
    server_ttfc_ms: DistributionStats
    pre_call_ms: DistributionStats
    visible_gen_tok_per_s: DistributionStats
    stage_median_ms: dict[str, float]
    quality_by_input_class: dict[str, dict[str, Any]]
    median_input_tokens: float | None
    rate_limit_or_retry_attempts: int
    input_ttfa_pairs: tuple[tuple[int, float], ...] = ()
    immature_pending_tasks: int = 0
    missing_cost_tasks: int = 0
    max_observed_task_cost_usd: float = 0.0
    stream_interruption_rate: float = 0.0
    deadline_completion_rate: float = 1.0
    aggregation_unit: str = "task"
    canary_run_id: str | None = None

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "feature_id": self.feature_id,
            "policy_version": self.policy_version,
            "experiment_arm": self.experiment_arm,
            "task_count": self.task_count,
            "successful_tasks": self.successful_tasks,
            "success_rate": round(self.success_rate, 4) if self.success_rate is not None else None,
            "outcome_coverage": round(self.outcome_coverage, 4),
            "cost_coverage": round(self.cost_coverage, 4),
            "total_cost_usd": round(self.total_cost_usd, 6),
            "cost_per_successful_task_usd": (
                round(self.cost_per_successful_task_usd, 6)
                if self.cost_per_successful_task_usd is not None
                else None
            ),
            "avg_attempts_per_task": round(self.avg_attempts_per_task, 3),
            "retry_spend_fraction": round(self.retry_spend_fraction, 4),
            "exact_cache_hit_rate": round(self.exact_cache_hit_rate, 4),
            "cached_input_fraction": (
                round(self.cached_input_fraction, 4) if self.cached_input_fraction is not None else None
            ),
            "total_task_ms_p50": self.total_task_ms.p50,
            "total_task_ms_p95": self.total_task_ms.p95,
            "total_task_ms_p99": self.total_task_ms.p99,
            "ttfa_ms_p50": self.ttfa_ms.p50,
            "ttfa_ms_p95": self.ttfa_ms.p95,
            "pre_call_ms_p50": self.pre_call_ms.p50,
        }


class DiagnosticsEngine:
    """Computes cohort metrics and diagnoses latency/cost bottlenecks from TraceStore."""

    def __init__(self, store: TraceStore) -> None:
        self._store = store

    def cohort_metrics(
        self,
        *,
        feature_id: str,
        policy_version: str,
        experiment_arm: str | None = None,
        canary_run_id: str | None = None,
        input_class: str | None = None,
        outcome_definition: str | None = None,
        maturity_window_seconds: float = 0.0,
        as_of_ts: float | None = None,
        aggregation_unit: str = "task",
    ) -> CohortMetrics:
        import time as _time

        all_tasks = self._store.get_tasks(
            feature_id=feature_id,
            policy_version=policy_version,
            experiment_arm=experiment_arm,
            canary_run_id=canary_run_id,
            input_class=input_class,
        )

        # Group tasks by evaluation unit FIRST so an open conversation with a newer follow-up
        # is never split across the maturity boundary.
        now_ts = _time.time() if as_of_ts is None else as_of_ts
        raw_units: dict[str, list] = defaultdict(list)
        for t in all_tasks:
            if as_of_ts is not None and t.start_ts > as_of_ts:
                continue
            unit_key = (t.conversation_id or t.task_id) if aggregation_unit == "conversation" else t.task_id
            raw_units[unit_key].append(t)

        if maturity_window_seconds > 0:
            units: dict[str, list] = {}
            immature_pending = 0
            for ukey, utasks in raw_units.items():
                latest_start = max(t.start_ts for t in utasks)
                if (now_ts - latest_start) >= maturity_window_seconds:
                    units[ukey] = utasks
                else:
                    immature_pending += 1
        else:
            units = raw_units
            immature_pending = 0

        unit_count = len(units)
        completed_units = 0
        on_time_units = 0
        error_units = 0
        stream_interrupted_units = 0
        exact_cache_hits = 0

        labeled_outcomes = 0
        pending_outcomes = 0
        successful_tasks = 0
        cost_complete_tasks = 0
        missing_cost_tasks = 0
        total_cost_usd = 0.0
        max_observed_unit_cost = 0.0
        retry_spend_usd = 0.0
        total_attempts = 0
        rate_limit_or_retry_attempts = 0

        total_input_tokens_all = 0
        total_cached_read_tokens = 0
        per_task_input_tokens: list[float] = []
        input_ttfa_pairs: list[tuple[int, float]] = []

        total_task_durations: list[float] = []
        critical_path_durations: list[float] = []
        ttfa_values: list[float] = []
        server_ttfc_values: list[float] = []
        pre_call_values: list[float] = []
        gen_rates: list[float] = []
        stage_durations: dict[str, list[float]] = defaultdict(list)

        class_totals: dict[str, int] = defaultdict(int)
        class_successes: dict[str, int] = defaultdict(int)

        for _unit_id, unit_tasks in units.items():
            unit_ok = all(t.status == TaskStatus.OK for t in unit_tasks)
            unit_on_time = unit_ok and all(
                (t.due_ts is None) or (t.end_ts is not None and t.end_ts <= t.due_ts)
                for t in unit_tasks
            )
            if unit_ok:
                completed_units += 1
            else:
                error_units += 1
            if unit_on_time:
                on_time_units += 1
            if any(t.status == TaskStatus.PARTIAL_STREAM_ERROR for t in unit_tasks):
                stream_interrupted_units += 1
            if all(t.cache_disposition == CacheDisposition.EXACT_HIT for t in unit_tasks):
                exact_cache_hits += 1

            unit_cost_complete = True
            unit_cost_sum = 0.0
            unit_duration_sum = 0.0
            has_duration = False
            latest_outcome = None
            unit_class = unit_tasks[0].input_class

            for task in unit_tasks:
                if task.duration_ms is not None:
                    unit_duration_sum += task.duration_ms
                    has_duration = True

                spans = self._store.get_spans_for_task(task.task_id)
                if spans:
                    critical_path_durations.append(compute_critical_path_ms(spans))

                provider_spans = [s for s in spans if s.operation in ("provider_call", "provider_stream")]
                total_attempts += len(provider_spans)

                attempt_retry_map: dict[str, bool] = {}
                if provider_spans:
                    first_call_start = min(s.start_ms for s in provider_spans)
                    pre_call_values.append(first_call_start)

                task_ttfa: float | None = None
                for s in spans:
                    stage_durations[s.operation].append(max(0.0, s.end_ms - s.start_ms))
                    if s.attempt_id:
                        is_retry = s.retry_or_fallback_reason is not None
                        attempt_retry_map[s.attempt_id] = is_retry
                        if is_retry or s.finish_reason == "rate_limit":
                            rate_limit_or_retry_attempts += 1
                    if s.ttfa_ms is not None:
                        ttfa_values.append(s.ttfa_ms)
                        if task_ttfa is None:
                            task_ttfa = s.ttfa_ms
                    if s.server_ttfc_ms is not None:
                        server_ttfc_values.append(s.server_ttfc_ms)
                    if (
                        s.visible_output_tokens is not None
                        and s.visible_output_tokens > 1
                        and s.ttfa_ms is not None
                        and s.last_visible_ms is not None
                        and s.last_visible_ms > s.ttfa_ms
                    ):
                        gen_s = (s.last_visible_ms - s.ttfa_ms) / 1000.0
                        gen_rates.append((s.visible_output_tokens - 1) / gen_s)

                usages = self._store.get_usage_for_task(
                    task.task_id,
                    primary_only=True,
                    as_of_ts=as_of_ts,
                )
                if task.cache_disposition == CacheDisposition.EXACT_HIT and not usages:
                    pass
                elif usages:
                    all_complete = all(
                        u.usage_completeness == UsageCompleteness.COMPLETE and u.cost_usd is not None
                        for u in usages
                    )
                    if not all_complete:
                        unit_cost_complete = False
                    task_input_sum = 0
                    for u in usages:
                        if u.cost_usd is not None:
                            unit_cost_sum += u.cost_usd
                            if attempt_retry_map.get(u.attempt_id, False):
                                retry_spend_usd += u.cost_usd
                        ord_in = u.input_tokens_ordinary or 0
                        cached_in = u.input_tokens_cached_read or 0
                        write_in = u.input_tokens_cache_write or 0
                        if (
                            u.input_tokens_ordinary is not None
                            or u.input_tokens_cached_read is not None
                            or u.input_tokens_cache_write is not None
                        ):
                            total_input_tokens_all += ord_in + cached_in + write_in
                            total_cached_read_tokens += cached_in
                            task_input_sum += ord_in + cached_in + write_in
                    if task_input_sum > 0:
                        per_task_input_tokens.append(float(task_input_sum))
                        if task_ttfa is not None:
                            input_ttfa_pairs.append((task_input_sum, task_ttfa))
                else:
                    unit_cost_complete = False

                out = self._store.get_latest_outcome_for_task(
                    task.task_id,
                    outcome_definition=outcome_definition,
                    as_of_ts=as_of_ts,
                )
                if out is not None:
                    if latest_outcome is None or out.observed_at >= latest_outcome.observed_at:
                        latest_outcome = out

            if has_duration:
                total_task_durations.append(unit_duration_sum)

            total_cost_usd += unit_cost_sum
            if unit_cost_complete:
                cost_complete_tasks += 1
                if unit_cost_sum > max_observed_unit_cost:
                    max_observed_unit_cost = unit_cost_sum
            else:
                missing_cost_tasks += 1

            if latest_outcome is not None:
                if latest_outcome.success is None:
                    pending_outcomes += 1
                else:
                    labeled_outcomes += 1
                    if latest_outcome.success:
                        successful_tasks += 1
                    if unit_class:
                        class_totals[unit_class] += 1
                        if latest_outcome.success:
                            class_successes[unit_class] += 1

        outcome_coverage = (labeled_outcomes / unit_count) if unit_count > 0 else 0.0
        cost_coverage = (cost_complete_tasks / unit_count) if unit_count > 0 else 0.0
        success_rate = (successful_tasks / labeled_outcomes) if labeled_outcomes > 0 else None
        cost_per_success = (total_cost_usd / successful_tasks) if successful_tasks > 0 else None
        avg_attempts = (total_attempts / unit_count) if unit_count > 0 else 0.0
        retry_spend_fraction = (retry_spend_usd / total_cost_usd) if total_cost_usd > 0 else 0.0
        exact_hit_rate = (exact_cache_hits / unit_count) if unit_count > 0 else 0.0
        stream_interruption_rate = (stream_interrupted_units / unit_count) if unit_count > 0 else 0.0
        deadline_completion_rate = (on_time_units / unit_count) if unit_count > 0 else 0.0
        cached_input_fraction = (
            (total_cached_read_tokens / total_input_tokens_all) if total_input_tokens_all > 0 else None
        )

        stage_medians = {
            op: compute_distribution(vals).p50 or 0.0 for op, vals in sorted(stage_durations.items())
        }
        quality_by_class = {
            cls: {
                "count": cnt,
                "successes": class_successes[cls],
                "success_rate": round(class_successes[cls] / cnt, 4),
            }
            for cls, cnt in sorted(class_totals.items())
        }
        median_in = compute_distribution(per_task_input_tokens).p50

        return CohortMetrics(
            feature_id=feature_id,
            policy_version=policy_version,
            experiment_arm=experiment_arm,
            task_count=unit_count,
            completed_tasks=completed_units,
            error_tasks=error_units,
            labeled_outcomes=labeled_outcomes,
            pending_outcomes=pending_outcomes,
            successful_tasks=successful_tasks,
            outcome_coverage=outcome_coverage,
            success_rate=success_rate,
            cost_complete_tasks=cost_complete_tasks,
            cost_coverage=cost_coverage,
            total_cost_usd=total_cost_usd,
            cost_per_successful_task_usd=cost_per_success,
            avg_attempts_per_task=avg_attempts,
            retry_spend_usd=retry_spend_usd,
            retry_spend_fraction=retry_spend_fraction,
            exact_cache_hits=exact_cache_hits,
            exact_cache_hit_rate=exact_hit_rate,
            cached_input_fraction=cached_input_fraction,
            total_task_ms=compute_distribution(total_task_durations),
            critical_path_ms=compute_distribution(critical_path_durations),
            ttfa_ms=compute_distribution(ttfa_values),
            server_ttfc_ms=compute_distribution(server_ttfc_values),
            pre_call_ms=compute_distribution(pre_call_values),
            visible_gen_tok_per_s=compute_distribution(gen_rates),
            stage_median_ms=stage_medians,
            quality_by_input_class=quality_by_class,
            median_input_tokens=median_in,
            rate_limit_or_retry_attempts=rate_limit_or_retry_attempts,
            input_ttfa_pairs=tuple(input_ttfa_pairs),
            immature_pending_tasks=immature_pending,
            missing_cost_tasks=missing_cost_tasks,
            max_observed_task_cost_usd=max_observed_unit_cost,
            stream_interruption_rate=stream_interruption_rate,
            deadline_completion_rate=deadline_completion_rate,
            aggregation_unit=aggregation_unit,
            canary_run_id=canary_run_id,
        )

    def diagnose_bottlenecks(self, metrics: CohortMetrics) -> list[BottleneckFinding]:
        """Identify dominant measured bottlenecks matching the system design playbooks."""
        findings: list[BottleneckFinding] = []
        total_p50 = metrics.total_task_ms.p50 or 0.0
        pre_p50 = metrics.pre_call_ms.p50 or 0.0
        ttfa_p50 = metrics.ttfa_ms.p50 or 0.0
        ttfa_p95 = metrics.ttfa_ms.p95 or 0.0

        # 1. Long wait before provider call
        if total_p50 > 0 and (pre_p50 / total_p50) >= 0.30:
            non_provider = {
                k: v
                for k, v in metrics.stage_median_ms.items()
                if k not in ("provider_call", "provider_stream")
            }
            largest = max(non_provider.items(), key=lambda kv: kv[1]) if non_provider else ("pre_call", pre_p50)
            findings.append(
                BottleneckFinding(
                    symptom="Long wait before the provider call",
                    evidence=(
                        f"Median pre-call wait is {pre_p50:.1f}ms ({pre_p50/total_p50:.0%} of {total_p50:.1f}ms median task time); "
                        f"largest measured pre-call stage is '{largest[0]}' ({largest[1]:.1f}ms)."
                    ),
                    first_experiment=(
                        f"Optimize '{largest[0]}' or parallelize independent retrieval calls before changing the model."
                    ),
                )
            )

        # 2a. Low prefix cache reuse (reported strictly as observed, without claiming input-length scaling)
        if (
            metrics.median_input_tokens is not None
            and metrics.median_input_tokens >= 300
            and (metrics.cached_input_fraction is None or metrics.cached_input_fraction < 0.25)
        ):
            cached_pct = (metrics.cached_input_fraction or 0.0) * 100.0
            findings.append(
                BottleneckFinding(
                    symptom="Low prefix cache reuse on long prompts",
                    evidence=(
                        f"Median input is {metrics.median_input_tokens:.0f} tokens with only {cached_pct:.1f}% cached-input fraction; "
                        f"median TTFA is {ttfa_p50:.1f}ms."
                    ),
                    first_experiment=(
                        "Hold model and output settings fixed. Stabilize static instructions/tools at the front of the prompt and test native prefix caching on realistically spaced requests."
                    ),
                )
            )

        # 2b. First answer slows as input grows (requires measured comparison across distinct input-length bands)
        if len(metrics.input_ttfa_pairs) >= 12:
            by_len = sorted(metrics.input_ttfa_pairs, key=lambda pair: pair[0])
            band = max(3, len(by_len) // 4)
            short_band = by_len[:band]
            long_band = by_len[-band:]
            short_in_med = compute_distribution([float(x[0]) for x in short_band]).p50 or 0.0
            long_in_med = compute_distribution([float(x[0]) for x in long_band]).p50 or 0.0
            short_ttfa_med = compute_distribution([x[1] for x in short_band]).p50 or 0.0
            long_ttfa_med = compute_distribution([x[1] for x in long_band]).p50 or 0.0
            if (
                short_in_med > 0
                and long_in_med >= 1.5 * short_in_med
                and short_ttfa_med > 0
                and long_ttfa_med >= 1.25 * short_ttfa_med
                and (long_ttfa_med - short_ttfa_med) >= 30.0
            ):
                findings.append(
                    BottleneckFinding(
                        symptom="First answer slows as input grows",
                        evidence=(
                            f"Short-input band (median {short_in_med:.0f} tokens, n={len(short_band)}) has median TTFA "
                            f"{short_ttfa_med:.1f}ms vs long-input band (median {long_in_med:.0f} tokens, n={len(long_band)}) "
                            f"at {long_ttfa_med:.1f}ms (+{long_ttfa_med - short_ttfa_med:.1f}ms)."
                        ),
                        first_experiment=(
                            "Compare stable-prefix caching and prompt trimming on long-input requests while holding model and output settings fixed."
                        ),
                    )
                )

        # 3. Sudden first-answer spikes at similar input sizes
        if ttfa_p50 > 0 and (ttfa_p95 / ttfa_p50) >= 2.2:
            findings.append(
                BottleneckFinding(
                    symptom="Sudden first-answer latency spikes",
                    evidence=(
                        f"TTFA p95 ({ttfa_p95:.1f}ms) is {ttfa_p95/ttfa_p50:.2f}x median ({ttfa_p50:.1f}ms); "
                        f"observed {metrics.rate_limit_or_retry_attempts} rate-limit/retry attempt(s)."
                    ),
                    first_experiment=(
                        "Inspect rate-limit events, retries, and local queue depth; interleave direct and proxied calls before assuming provider queueing."
                    ),
                )
            )

        # 4. First answer is fast but completion is slow
        if total_p50 > 0 and ttfa_p50 > 0 and ((total_p50 - ttfa_p50) / total_p50) >= 0.60:
            findings.append(
                BottleneckFinding(
                    symptom="First answer is fast but completion is slow",
                    evidence=(
                        f"Median TTFA is {ttfa_p50:.1f}ms, but total median task time is {total_p50:.1f}ms "
                        f"({(total_p50 - ttfa_p50):.1f}ms spent after first answer)."
                    ),
                    first_experiment=(
                        "Split generation duration, output length, tool waits, and postprocessing. If output length dominates, test a shorter output contract."
                    ),
                )
            )

        # 5. Cheap calls produce expensive tasks (retries / fallbacks)
        if metrics.avg_attempts_per_task >= 1.25 or metrics.retry_spend_fraction >= 0.15:
            findings.append(
                BottleneckFinding(
                    symptom="Retries or fallbacks inflate total task cost",
                    evidence=(
                        f"Average attempts per task is {metrics.avg_attempts_per_task:.2f} and "
                        f"retry/fallback spend accounts for {metrics.retry_spend_fraction:.1%} of total cost."
                    ),
                    first_experiment=(
                        "Compare the full cascade/retry path against one fixed model on the same task cohort."
                    ),
                )
            )

        return findings


def _wilson_bounds(successes: int, total: int, z: float) -> tuple[float, float]:
    """Wilson score interval (lower, upper) for one binomial proportion."""
    if total <= 0:
        return 0.0, 1.0
    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p)) / total + z2 / (4.0 * total * total))) / denom
    return max(0.0, center - half), min(1.0, center + half)


def newcombe_wilson_quality_loss_upper_bound(
    ctrl_successes: int,
    ctrl_n: int,
    cand_successes: int,
    cand_n: int,
    z: float = 1.6448536269514722,
) -> float:
    """One-sided upper confidence bound on quality loss (p_control - p_candidate).

    Uses the Newcombe-Wilson hybrid score method so boundary rates (e.g., 100%
    success in both arms) retain a non-zero uncertainty width.
    """
    p1 = ctrl_successes / ctrl_n
    p2 = cand_successes / cand_n
    _, u1 = _wilson_bounds(ctrl_successes, ctrl_n, z)
    l2, _ = _wilson_bounds(cand_successes, cand_n, z)
    return (p1 - p2) + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)


def evaluate_canary(
    control: CohortMetrics,
    candidate: CohortMetrics,
    criteria: CanaryAcceptanceCriteria,
    *,
    canary_run_id: str | None = None,
    segment: str | None = None,
) -> CanaryDecision:
    """Evaluate a live canary against predeclared quality, latency, savings, missing-data, and class criteria."""
    run_id = canary_run_id or candidate.canary_run_id or control.canary_run_id
    reasons: list[str] = []

    # 1. Check measurement sufficiency and coverage first
    if control.task_count < criteria.min_samples_per_arm:
        reasons.append(
            f"Control sample count ({control.task_count}) is below minimum ({criteria.min_samples_per_arm})."
        )
    if candidate.task_count < criteria.min_samples_per_arm:
        reasons.append(
            f"Candidate sample count ({candidate.task_count}) is below minimum ({criteria.min_samples_per_arm})."
        )
    if control.outcome_coverage < criteria.min_outcome_coverage:
        reasons.append(
            f"Control outcome coverage ({control.outcome_coverage:.1%}) is below minimum ({criteria.min_outcome_coverage:.1%})."
        )
    if candidate.outcome_coverage < criteria.min_outcome_coverage:
        reasons.append(
            f"Candidate outcome coverage ({candidate.outcome_coverage:.1%}) is below minimum ({criteria.min_outcome_coverage:.1%})."
        )
    if control.cost_coverage < criteria.min_cost_coverage:
        reasons.append(
            f"Control cost coverage ({control.cost_coverage:.1%}) is below minimum ({criteria.min_cost_coverage:.1%})."
        )
    if candidate.cost_coverage < criteria.min_cost_coverage:
        reasons.append(
            f"Candidate cost coverage ({candidate.cost_coverage:.1%}) is below minimum ({criteria.min_cost_coverage:.1%})."
        )

    if reasons:
        return CanaryDecision(
            feature_id=control.feature_id,
            control_policy_version=control.policy_version,
            candidate_policy_version=candidate.policy_version,
            verdict=CanaryVerdict.HOLD_INCONCLUSIVE,
            reasons=tuple(reasons),
            control_summary=control.to_summary_dict(),
            candidate_summary=candidate.to_summary_dict(),
            canary_run_id=run_id,
            segment=segment,
        )

    # 2. Check zero-success or undefined ratios
    if control.success_rate is None or control.cost_per_successful_task_usd is None:
        return CanaryDecision(
            feature_id=control.feature_id,
            control_policy_version=control.policy_version,
            candidate_policy_version=candidate.policy_version,
            verdict=CanaryVerdict.HOLD_INCONCLUSIVE,
            reasons=("Control cohort has zero successful tasks; cost per successful task is undefined.",),
            control_summary=control.to_summary_dict(),
            candidate_summary=candidate.to_summary_dict(),
            canary_run_id=run_id,
            segment=segment,
        )

    if candidate.success_rate is None or candidate.cost_per_successful_task_usd is None:
        return CanaryDecision(
            feature_id=control.feature_id,
            control_policy_version=control.policy_version,
            candidate_policy_version=candidate.policy_version,
            verdict=CanaryVerdict.REJECT_ROLLBACK,
            reasons=("Candidate cohort has zero successful tasks.",),
            control_summary=control.to_summary_dict(),
            candidate_summary=candidate.to_summary_dict(),
            canary_run_id=run_id,
            segment=segment,
        )

    # 3. Check hard rejection thresholds (observed quality, feature-specific latency, savings, critical classes)
    reject_reasons: list[str] = []
    hold_reasons: list[str] = []

    quality_loss = control.success_rate - candidate.success_rate
    quality_loss_upper = newcombe_wilson_quality_loss_upper_bound(
        control.successful_tasks,
        control.labeled_outcomes,
        candidate.successful_tasks,
        candidate.labeled_outcomes,
        z=criteria.quality_confidence_z,
    )
    if quality_loss > criteria.max_quality_loss:
        reject_reasons.append(
            f"Observed quality loss ({quality_loss:.2%}) exceeds maximum allowed ({criteria.max_quality_loss:.2%})."
        )

    # Feature-specific latency & workload metric
    latency_summary = ""
    if criteria.latency_metric == LatencyMetric.TTFA_P95:
        cand_ttfa_p95 = candidate.ttfa_ms.p95
        if cand_ttfa_p95 is None or cand_ttfa_p95 > criteria.p95_latency_budget_ms:
            reject_reasons.append(
                f"Candidate TTFA p95 ({cand_ttfa_p95}ms) exceeds budget ({criteria.p95_latency_budget_ms:.1f}ms)."
            )
        else:
            latency_summary = f"Candidate TTFA p95 ({cand_ttfa_p95:.1f}ms) is within budget ({criteria.p95_latency_budget_ms:.1f}ms)."
        if (
            criteria.max_stream_interruption_rate is not None
            and candidate.stream_interruption_rate > criteria.max_stream_interruption_rate
        ):
            reject_reasons.append(
                f"Candidate stream interruption rate ({candidate.stream_interruption_rate:.2%}) "
                f"exceeds maximum ({criteria.max_stream_interruption_rate:.2%})."
            )
    elif criteria.latency_metric == LatencyMetric.BATCH_DEADLINE_COMPLETION:
        min_comp = criteria.min_deadline_completion_rate if criteria.min_deadline_completion_rate is not None else 0.99
        if candidate.deadline_completion_rate < min_comp:
            reject_reasons.append(
                f"Candidate deadline completion rate ({candidate.deadline_completion_rate:.2%}) "
                f"is below minimum ({min_comp:.2%})."
            )
        else:
            latency_summary = (
                f"Candidate deadline completion rate ({candidate.deadline_completion_rate:.2%}) meets minimum ({min_comp:.2%})."
            )
    else:
        cand_p95 = candidate.total_task_ms.p95
        if cand_p95 is None or cand_p95 > criteria.p95_latency_budget_ms:
            reject_reasons.append(
                f"Candidate p95 latency ({cand_p95}ms) exceeds budget ({criteria.p95_latency_budget_ms:.1f}ms)."
            )
        else:
            latency_summary = f"Candidate p95 latency ({cand_p95:.1f}ms) is within budget ({criteria.p95_latency_budget_ms:.1f}ms)."

    # Observed savings check
    savings_pct = (
        (control.cost_per_successful_task_usd - candidate.cost_per_successful_task_usd)
        / control.cost_per_successful_task_usd
        if control.cost_per_successful_task_usd > 0
        else 0.0
    )
    if savings_pct < criteria.min_savings_pct:
        reject_reasons.append(
            f"Cost per successful task savings ({savings_pct:.1%}) is below minimum worthwhile savings ({criteria.min_savings_pct:.1%})."
        )

    # Critical input-class guardrails
    for cc in criteria.critical_classes:
        ctrl_cls = control.quality_by_input_class.get(cc.input_class)
        cand_cls = candidate.quality_by_input_class.get(cc.input_class)
        if not ctrl_cls or not cand_cls:
            hold_reasons.append(
                f"Critical class '{cc.input_class}' has no labeled observations in one or both arms."
            )
            continue
        if ctrl_cls["count"] < cc.min_samples_per_arm or cand_cls["count"] < cc.min_samples_per_arm:
            hold_reasons.append(
                f"Critical class '{cc.input_class}' sample count "
                f"(control={ctrl_cls['count']}, candidate={cand_cls['count']}) "
                f"is below minimum ({cc.min_samples_per_arm})."
            )
            continue
        cls_loss = ctrl_cls["success_rate"] - cand_cls["success_rate"]
        cls_upper = newcombe_wilson_quality_loss_upper_bound(
            ctrl_cls["successes"],
            ctrl_cls["count"],
            cand_cls["successes"],
            cand_cls["count"],
            z=criteria.quality_confidence_z,
        )
        if cls_loss > cc.max_quality_loss:
            reject_reasons.append(
                f"Critical class '{cc.input_class}' quality loss ({cls_loss:.2%}) "
                f"exceeds class limit ({cc.max_quality_loss:.2%})."
            )
        elif cls_upper > cc.max_quality_loss:
            hold_reasons.append(
                f"Critical class '{cc.input_class}' upper quality loss bound ({cls_upper:.2%}) "
                f"exceeds class limit ({cc.max_quality_loss:.2%})."
            )

    if reject_reasons:
        return CanaryDecision(
            feature_id=control.feature_id,
            control_policy_version=control.policy_version,
            candidate_policy_version=candidate.policy_version,
            verdict=CanaryVerdict.REJECT_ROLLBACK,
            reasons=tuple(reject_reasons),
            control_summary=control.to_summary_dict(),
            candidate_summary=candidate.to_summary_dict(),
            canary_run_id=run_id,
            segment=segment,
        )

    # 4. Missing-cost sensitivity check: hold if unresolved costs have no defensible bound or erase savings
    if candidate.missing_cost_tasks > 0 and control.cost_per_successful_task_usd > 0:
        upper_per_missing = criteria.missing_cost_upper_bound_usd
        if upper_per_missing is None:
            hold_reasons.append(
                f"Missing billing sensitivity: {candidate.missing_cost_tasks} candidate unit(s) have "
                f"unresolved costs and no policy-derived missing_cost_upper_bound_usd is configured. "
                f"Hold promotion until billing reconciles or an explicit upper bound is supplied."
            )
        else:
            worst_case_cand_total = candidate.total_cost_usd + candidate.missing_cost_tasks * upper_per_missing
            worst_case_cand_cpst = worst_case_cand_total / candidate.successful_tasks
            worst_case_savings = (
                control.cost_per_successful_task_usd - worst_case_cand_cpst
            ) / control.cost_per_successful_task_usd
            if worst_case_savings < criteria.min_savings_pct:
                hold_reasons.append(
                    f"Missing billing sensitivity: {candidate.missing_cost_tasks} candidate unit(s) have "
                    f"unresolved costs; at ${upper_per_missing:.4f} upper bound per missing unit, "
                    f"savings drop from {savings_pct:.1%} to {worst_case_savings:.1%} "
                    f"(below minimum {criteria.min_savings_pct:.1%}). Hold until billing reconciles."
                )

    # 5. Require one-sided confidence bound on aggregate quality loss to fall within allowed margin
    if quality_loss_upper > criteria.max_quality_loss:
        hold_reasons.append(
            f"Insufficient quality evidence: observed quality loss is {quality_loss:.2%}, "
            f"but the one-sided upper confidence bound ({quality_loss_upper:.2%}) exceeds "
            f"the maximum allowed loss ({criteria.max_quality_loss:.2%}). Collect more labeled outcomes."
        )

    if hold_reasons:
        return CanaryDecision(
            feature_id=control.feature_id,
            control_policy_version=control.policy_version,
            candidate_policy_version=candidate.policy_version,
            verdict=CanaryVerdict.HOLD_INCONCLUSIVE,
            reasons=tuple(hold_reasons),
            control_summary=control.to_summary_dict(),
            candidate_summary=candidate.to_summary_dict(),
            canary_run_id=run_id,
            segment=segment,
        )

    return CanaryDecision(
        feature_id=control.feature_id,
        control_policy_version=control.policy_version,
        candidate_policy_version=candidate.policy_version,
        verdict=CanaryVerdict.PROMOTE,
        reasons=(
            f"Savings of {savings_pct:.1%} in cost per successful task meet minimum {criteria.min_savings_pct:.1%}.",
            f"Quality delta ({-quality_loss:+.2%}) and one-sided upper loss bound ({quality_loss_upper:.2%}) are within allowed loss ({criteria.max_quality_loss:.2%}).",
            latency_summary,
        ),
        control_summary=control.to_summary_dict(),
        candidate_summary=candidate.to_summary_dict(),
        canary_run_id=run_id,
        segment=segment,
    )


def evaluate_canary_by_segment(
    store: TraceStore,
    canary: CanaryConfig,
    *,
    as_of_ts: float | None = None,
) -> dict[str, CanaryDecision]:
    """Evaluate a canary run independently per input_class segment.

    Answers 'which requests should use this policy?' by returning a separate
    PROMOTE / REJECT_ROLLBACK / HOLD_INCONCLUSIVE decision for each observed class.
    """
    tasks = store.get_tasks(feature_id=canary.feature_id, canary_run_id=canary.canary_run_id)
    segments = sorted({t.input_class for t in tasks if t.input_class})
    diag = DiagnosticsEngine(store)
    decisions: dict[str, CanaryDecision] = {}

    for seg in segments:
        ctrl = diag.cohort_metrics(
            feature_id=canary.feature_id,
            policy_version=canary.control_policy_version,
            experiment_arm="control",
            canary_run_id=canary.canary_run_id,
            input_class=seg,
            outcome_definition=canary.outcome_definition,
            maturity_window_seconds=canary.maturity_window_seconds,
            as_of_ts=as_of_ts,
            aggregation_unit=canary.assignment_unit,
        )
        cand = diag.cohort_metrics(
            feature_id=canary.feature_id,
            policy_version=canary.candidate_policy_version,
            experiment_arm="candidate",
            canary_run_id=canary.canary_run_id,
            input_class=seg,
            outcome_definition=canary.outcome_definition,
            maturity_window_seconds=canary.maturity_window_seconds,
            as_of_ts=as_of_ts,
            aggregation_unit=canary.assignment_unit,
        )
        # Segment-specific criteria (drop other classes from critical_classes to avoid cross-segment checks)
        seg_critical = tuple(cc for cc in canary.criteria.critical_classes if cc.input_class == seg)
        seg_criteria = CanaryAcceptanceCriteria(
            max_quality_loss=canary.criteria.max_quality_loss,
            p95_latency_budget_ms=canary.criteria.p95_latency_budget_ms,
            min_savings_pct=canary.criteria.min_savings_pct,
            min_samples_per_arm=canary.criteria.min_samples_per_arm,
            min_outcome_coverage=canary.criteria.min_outcome_coverage,
            min_cost_coverage=canary.criteria.min_cost_coverage,
            quality_confidence_z=canary.criteria.quality_confidence_z,
            latency_metric=canary.criteria.latency_metric,
            max_stream_interruption_rate=canary.criteria.max_stream_interruption_rate,
            min_deadline_completion_rate=canary.criteria.min_deadline_completion_rate,
            missing_cost_upper_bound_usd=canary.criteria.missing_cost_upper_bound_usd,
            critical_classes=seg_critical,
        )
        decisions[seg] = evaluate_canary(
            ctrl,
            cand,
            seg_criteria,
            canary_run_id=canary.canary_run_id,
            segment=seg,
        )
    return decisions

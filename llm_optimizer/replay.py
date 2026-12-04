"""Offline paired replay runner for evaluating candidate policies outside user traffic."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from llm_optimizer.accounting import PriceBook
from llm_optimizer.adapters.base import ProviderAdapter
from llm_optimizer.cache import ExactResponseCache
from llm_optimizer.diagnostics import CohortMetrics, DiagnosticsEngine
from llm_optimizer.models import FeaturePolicy
from llm_optimizer.policy import PolicySelector
from llm_optimizer.prompts import PromptBuilder
from llm_optimizer.store import AsyncTraceRecorder, TraceStore
from llm_optimizer.wrapper import FeatureWrapper


@dataclass(frozen=True)
class ReplayExample:
    """Explicitly selected, redacted evaluation example for offline replay."""

    example_id: str
    tenant_scope: str
    feature_input: dict[str, Any]
    expected_label: Any
    input_class: str = "default"
    source_data_version: str | None = None


@dataclass(frozen=True)
class ReplayCandidateResult:
    """Paired replay comparison of one candidate policy against the baseline."""

    policy_version: str
    metrics: CohortMetrics
    savings_pct: float | None
    quality_delta: float | None
    p95_latency_delta_ms: float | None
    failures_by_input_class: dict[str, int]


@dataclass(frozen=True)
class ReplayReport:
    """Full paired offline replay report."""

    feature_id: str
    dataset_size: int
    baseline: CohortMetrics
    candidates: tuple[ReplayCandidateResult, ...]


class OfflineReplayer:
    """Runs baseline and candidate policies on identical paired inputs in an isolated store."""

    def __init__(
        self,
        *,
        prompt_builder: PromptBuilder,
        adapter_factory: Callable[[], dict[str, ProviderAdapter]],
        price_book: PriceBook | None = None,
    ) -> None:
        self._prompt_builder = prompt_builder
        self._adapter_factory = adapter_factory
        self._price_book = price_book or PriceBook.default()

    def run(
        self,
        *,
        dataset: list[ReplayExample],
        baseline_policy: FeaturePolicy,
        candidate_policies: list[FeaturePolicy],
        evaluator: Callable[[str, Any], bool],
        outcome_definition: str = "offline_replay_match",
        outcome_version: str = "v1",
    ) -> ReplayReport:
        baseline_metrics, _ = self._run_single_policy(
            dataset=dataset,
            policy=baseline_policy,
            evaluator=evaluator,
            outcome_definition=outcome_definition,
            outcome_version=outcome_version,
        )

        candidate_results: list[ReplayCandidateResult] = []
        for cand in candidate_policies:
            cand_metrics, failures_by_class = self._run_single_policy(
                dataset=dataset,
                policy=cand,
                evaluator=evaluator,
                outcome_definition=outcome_definition,
                outcome_version=outcome_version,
            )
            savings_pct: float | None = None
            if (
                baseline_metrics.cost_per_successful_task_usd
                and cand_metrics.cost_per_successful_task_usd is not None
                and baseline_metrics.cost_per_successful_task_usd > 0
            ):
                savings_pct = (
                    baseline_metrics.cost_per_successful_task_usd
                    - cand_metrics.cost_per_successful_task_usd
                ) / baseline_metrics.cost_per_successful_task_usd

            quality_delta: float | None = None
            if baseline_metrics.success_rate is not None and cand_metrics.success_rate is not None:
                quality_delta = cand_metrics.success_rate - baseline_metrics.success_rate

            p95_delta: float | None = None
            if baseline_metrics.total_task_ms.p95 is not None and cand_metrics.total_task_ms.p95 is not None:
                p95_delta = cand_metrics.total_task_ms.p95 - baseline_metrics.total_task_ms.p95

            candidate_results.append(
                ReplayCandidateResult(
                    policy_version=cand.policy_version,
                    metrics=cand_metrics,
                    savings_pct=savings_pct,
                    quality_delta=quality_delta,
                    p95_latency_delta_ms=p95_delta,
                    failures_by_input_class=failures_by_class,
                )
            )

        return ReplayReport(
            feature_id=baseline_policy.feature_id,
            dataset_size=len(dataset),
            baseline=baseline_metrics,
            candidates=tuple(candidate_results),
        )

    def _run_single_policy(
        self,
        *,
        dataset: list[ReplayExample],
        policy: FeaturePolicy,
        evaluator: Callable[[str, Any], bool],
        outcome_definition: str,
        outcome_version: str,
    ) -> tuple[CohortMetrics, dict[str, int]]:
        store = TraceStore(":memory:")
        recorder = AsyncTraceRecorder(store)
        cache = ExactResponseCache(":memory:")
        selector = PolicySelector(registry=None, default_policies={policy.feature_id: policy})
        wrapper = FeatureWrapper(
            policy_selector=selector,
            prompt_builder=self._prompt_builder,
            adapters=self._adapter_factory(),
            recorder=recorder,
            price_book=self._price_book,
            exact_cache=cache,
        )

        failures_by_class: dict[str, int] = {}
        for ex in dataset:
            task_id = f"replay_{policy.policy_version}_{ex.example_id}"
            try:
                res = wrapper.execute(
                    feature_id=policy.feature_id,
                    tenant_scope=ex.tenant_scope,
                    feature_input=ex.feature_input,
                    task_id=task_id,
                    source_data_version=ex.source_data_version,
                    input_class=ex.input_class,
                )
                ok = evaluator(res.output_text, ex.expected_label)
            except Exception:
                ok = False

            if not ok:
                failures_by_class[ex.input_class] = failures_by_class.get(ex.input_class, 0) + 1

            wrapper.record_outcome(
                task_id=task_id,
                outcome_definition=outcome_definition,
                outcome_version=outcome_version,
                label_source="offline_replay_rubric",
                success=ok,
            )

        recorder.flush()
        metrics = DiagnosticsEngine(store).cohort_metrics(
            feature_id=policy.feature_id,
            policy_version=policy.policy_version,
        )
        recorder.close()
        cache.close()
        store.close()
        return metrics, failures_by_class

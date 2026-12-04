"""Comprehensive unit and integration tests for the LLM cost and latency optimizer."""

from __future__ import annotations

import json
import time
import unittest
from unittest.mock import patch

from llm_optimizer.accounting import (
    PriceBook,
    compute_critical_path_ms,
    compute_usage_cost,
    normalize_provider_usage,
)
from llm_optimizer.adapters.anthropic_adapter import AnthropicAdapter
from llm_optimizer.adapters.base import AdapterRequest, ProviderError
from llm_optimizer.adapters.mock import MockProviderAdapter
from llm_optimizer.adapters.openai_adapter import OpenAIAdapter
from llm_optimizer.cache import ExactCacheKey, ExactResponseCache
from llm_optimizer.diagnostics import (
    CohortMetrics,
    DiagnosticsEngine,
    DistributionStats,
    compute_distribution,
    evaluate_canary,
    newcombe_wilson_quality_loss_upper_bound,
)
from llm_optimizer.models import (
    CacheDisposition,
    CachePermissions,
    CanaryAcceptanceCriteria,
    CanaryConfig,
    CanaryVerdict,
    FallbackRule,
    FeaturePolicy,
    Message,
    ProviderCapabilities,
    SpanRecord,
    TaskStatus,
    UsageCompleteness,
    UsageRecord,
)
from llm_optimizer.pilot import run_ticket_classifier_pilot
from llm_optimizer.policy import PolicySelector
from llm_optimizer.prompts import PromptBuilder, PromptTemplate
from llm_optimizer.registry import PolicyCompatibilityError, PolicyRegistry
from llm_optimizer.store import AsyncTraceRecorder, TraceStore
from llm_optimizer.wrapper import FeatureWrapper


def _simple_prompt_builder() -> PromptBuilder:
    pb = PromptBuilder()
    pb.register(
        PromptTemplate(
            prompt_version="p1",
            render_fn=lambda inp, cache: (
                [
                    Message(
                        role="system",
                        content="Static instruction block " * 20,
                        cache_control="ephemeral" if cache else None,
                    ),
                    Message(role="user", content=inp["text"]),
                ],
                [],
            ),
        )
    )
    return pb


class AccountingTests(unittest.TestCase):
    def test_openai_non_overlapping_cached_token_pricing(self) -> None:
        # Design spec example: 1,000 total input tokens including 800 cached reads
        # must price 200 ordinary input tokens + 800 cached reads (no double counting).
        raw = {
            "prompt_tokens": 1000,
            "prompt_tokens_details": {"cached_tokens": 800},
            "completion_tokens": 100,
        }
        norm = normalize_provider_usage("openai", raw)
        self.assertEqual(norm.input_tokens_ordinary, 200)
        self.assertEqual(norm.input_tokens_cached_read, 800)
        self.assertEqual(norm.output_tokens, 100)
        self.assertEqual(norm.completeness, UsageCompleteness.COMPLETE)

        pb = PriceBook.default()
        pricing = pb.get("v1", "openai", "gpt-4o")
        cost, comp = compute_usage_cost(norm, pricing)
        self.assertEqual(comp, UsageCompleteness.COMPLETE)
        # Expected: 200/1e6 * 2.50 + 800/1e6 * 1.25 + 100/1e6 * 10.00 = 0.0005 + 0.001 + 0.001 = 0.0025
        self.assertAlmostEqual(cost, 0.0025, places=8)

    def test_anthropic_non_overlapping_usage(self) -> None:
        raw = {
            "input_tokens": 200,
            "cache_read_input_tokens": 800,
            "cache_creation_input_tokens": 500,
            "output_tokens": 100,
        }
        norm = normalize_provider_usage("anthropic", raw)
        self.assertEqual(norm.input_tokens_ordinary, 200)
        self.assertEqual(norm.input_tokens_cached_read, 800)
        self.assertEqual(norm.input_tokens_cache_write, 500)
        self.assertEqual(norm.output_tokens, 100)

        pricing = PriceBook.default().get("v1", "anthropic", "claude-3-5-sonnet-latest")
        cost, comp = compute_usage_cost(norm, pricing)
        self.assertEqual(comp, UsageCompleteness.COMPLETE)
        expected = (200 * 3.00 + 800 * 0.30 + 500 * 3.75 + 100 * 15.00) / 1_000_000.0
        self.assertAlmostEqual(cost, expected, places=8)

    def test_missing_usage_preserves_unknown(self) -> None:
        norm = normalize_provider_usage("openai", None)
        self.assertIsNone(norm.input_tokens_ordinary)
        self.assertIsNone(norm.output_tokens)
        self.assertEqual(norm.completeness, UsageCompleteness.UNKNOWN)
        cost, comp = compute_usage_cost(norm, PriceBook.default().get("v1", "openai", "gpt-4o"))
        self.assertIsNone(cost)
        self.assertEqual(comp, UsageCompleteness.UNKNOWN)

    def test_critical_path_merges_overlapping_parallel_spans(self) -> None:
        spans = [
            SpanRecord("s1", "t1", None, None, "retrieval_a", None, None, 0.0, 100.0),
            SpanRecord("s2", "t1", None, None, "retrieval_b", None, None, 10.0, 120.0),
            SpanRecord("s3", "t1", None, "a1", "provider_call", "mock", "gpt-4o", 120.0, 300.0),
        ]
        self.assertAlmostEqual(compute_critical_path_ms(spans), 300.0, places=3)


class StoreAndCacheTests(unittest.TestCase):
    def test_event_deduplication_and_usage_reconciliation(self) -> None:
        store = TraceStore(":memory:")
        s = SpanRecord("ev_dup", "t1", None, "att1", "provider_call", "mock", "gpt-4o", 0.0, 50.0)
        self.assertTrue(store.record_span(s))
        self.assertFalse(store.record_span(s))  # deduplicated
        self.assertEqual(len(store.get_spans_for_task("t1")), 1)

        incomplete = UsageRecord(
            event_id="u1",
            attempt_id="att1",
            task_id="t1",
            provider="mock",
            model="gpt-4o",
            provider_request_id="req1",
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
            usage_completeness=UsageCompleteness.INCOMPLETE,
        )
        store.record_usage(incomplete)
        reconciled = UsageRecord(
            event_id="u2",
            attempt_id="att1",
            task_id="t1",
            provider="mock",
            model="gpt-4o",
            provider_request_id="req1",
            model_revision="gpt-4o-2026-01",
            input_tokens_ordinary=100,
            input_tokens_cached_read=0,
            input_tokens_cache_write=0,
            output_tokens=20,
            hidden_reasoning_tokens=0,
            billed_units={"input_tokens_ordinary": 100, "output_tokens": 20},
            cost_usd=0.00045,
            currency="USD",
            price_version="v1",
            usage_completeness=UsageCompleteness.COMPLETE,
        )
        store.reconcile_usage(reconciled)
        primary = store.get_usage_for_task("t1", primary_only=True)
        self.assertEqual(len(primary), 1)
        self.assertEqual(primary[0].event_id, "u2")
        self.assertEqual(primary[0].usage_completeness, UsageCompleteness.COMPLETE)
        store.close()

    def test_exact_cache_tenant_isolation_and_ttl(self) -> None:
        cache = ExactResponseCache(":memory:")
        key_a = ExactCacheKey("tenant_a", "hash1", "mock", "gpt-4o", {}, "p1", "none", 512, "v1")
        key_b = ExactCacheKey("tenant_b", "hash1", "mock", "gpt-4o", {}, "p1", "none", 512, "v1")
        key_v2 = ExactCacheKey("tenant_a", "hash1", "mock", "gpt-4o", {}, "p1", "none", 512, "v2")
        key_short = ExactCacheKey("tenant_a", "hash1", "mock", "gpt-4o", {}, "p1", "none", 64, "v1")

        cache.put(key_a, "secret_a", ttl_seconds=60, now=1000.0)
        self.assertIsNotNone(cache.get(key_a, now=1010.0))
        self.assertIsNone(cache.get(key_b, now=1010.0))  # cross-tenant isolation
        self.assertIsNone(cache.get(key_v2, now=1010.0))  # source data version isolation
        self.assertIsNone(cache.get(key_short, now=1010.0))  # max_output_tokens isolation
        self.assertIsNone(cache.get(key_a, now=1061.0))  # TTL expiry
        cache.close()

    def test_fallback_response_not_cached_under_primary_key(self) -> None:
        store = TraceStore(":memory:")
        recorder = AsyncTraceRecorder(store)
        cache = ExactResponseCache(":memory:")
        adapter = MockProviderAdapter(response_fn=lambda req: f"from:{req.model}")
        adapter.inject_faults(
            [
                ProviderError("503", error_type="server_error", retryable=True),
                None,  # fallback succeeds
                None,  # next request primary succeeds
            ]
        )
        pol = FeaturePolicy(
            "f1",
            "v1",
            "mock",
            "gpt-4o",
            "p1",
            retry_budget=0,
            cache_permissions=CachePermissions(exact_response_cache=True),
            fallback_rules=(FallbackRule(provider="mock", model="gpt-4o-mini"),),
        )
        wrapper = FeatureWrapper(
            policy_selector=PolicySelector(None, {"f1": pol}),
            prompt_builder=_simple_prompt_builder(),
            adapters={"mock": adapter},
            recorder=recorder,
            exact_cache=cache,
        )

        r1 = wrapper.execute(feature_id="f1", tenant_scope="t1", feature_input={"text": "same"})
        self.assertEqual(r1.output_text, "from:gpt-4o-mini")
        self.assertEqual(r1.cache_disposition, CacheDisposition.MISS)

        # Next request must NOT receive cached fallback answer; it must call primary gpt-4o
        r2 = wrapper.execute(feature_id="f1", tenant_scope="t1", feature_input={"text": "same"})
        self.assertEqual(r2.output_text, "from:gpt-4o")
        self.assertEqual(r2.cache_disposition, CacheDisposition.MISS)

        # Third request now hits cache populated by primary gpt-4o
        r3 = wrapper.execute(feature_id="f1", tenant_scope="t1", feature_input={"text": "same"})
        self.assertEqual(r3.output_text, "from:gpt-4o")
        self.assertEqual(r3.cache_disposition, CacheDisposition.EXACT_HIT)

        recorder.close()
        cache.close()
        store.close()


class PolicyAndRegistryTests(unittest.TestCase):
    def test_rejects_incompatible_policy_capabilities(self) -> None:
        reg = PolicyRegistry(":memory:")
        pol = FeaturePolicy(
            feature_id="chat",
            policy_version="v1",
            provider="mock",
            model="gpt-4o",
            prompt_version="p1",
            requires_streaming=True,
        )
        with self.assertRaises(PolicyCompatibilityError):
            reg.register_policy(
                pol,
                capabilities=ProviderCapabilities(streaming=False, tool_calls=True),
            )
        reg.close()

    def test_local_fallback_when_registry_unavailable_and_sticky_canary(self) -> None:
        reg = PolicyRegistry(":memory:")
        base = FeaturePolicy("f1", "v1", "mock", "gpt-4o", "p1")
        cand = FeaturePolicy("f1", "v2", "mock", "gpt-4o-mini", "p1")
        reg.register_policy(base, activate=True)
        reg.register_policy(cand)
        reg.start_canary(CanaryConfig("f1", "v1", "v2", candidate_traffic_pct=50.0))

        selector = PolicySelector(registry=reg, default_policies={"f1": base})
        # Sticky conversation assignment
        first = selector.select("f1", task_id="t1", conversation_id="conv_sticky_42")
        second = selector.select("f1", task_id="t2", conversation_id="conv_sticky_42")
        self.assertEqual(first.experiment_arm, second.experiment_arm)
        self.assertEqual(first.policy.policy_version, second.policy.policy_version)

        # Simulate registry outage (closing DB)
        reg.close()
        fallback = selector.select("f1", task_id="t3")
        self.assertTrue(fallback.from_local_fallback)
        self.assertEqual(fallback.policy.policy_version, "v1")


class WrapperExecutionAndStreamingTests(unittest.TestCase):
    def test_exact_cache_hit_skips_provider(self) -> None:
        store = TraceStore(":memory:")
        recorder = AsyncTraceRecorder(store)
        cache = ExactResponseCache(":memory:")
        adapter = MockProviderAdapter()
        pol = FeaturePolicy(
            "f1",
            "v1",
            "mock",
            "gpt-4o",
            "p1",
            cache_permissions=CachePermissions(exact_response_cache=True),
        )
        wrapper = FeatureWrapper(
            policy_selector=PolicySelector(None, {"f1": pol}),
            prompt_builder=_simple_prompt_builder(),
            adapters={"mock": adapter},
            recorder=recorder,
            exact_cache=cache,
        )

        r1 = wrapper.execute(feature_id="f1", tenant_scope="t1", feature_input={"text": "hello"})
        r2 = wrapper.execute(feature_id="f1", tenant_scope="t1", feature_input={"text": "hello"})
        self.assertEqual(r1.cache_disposition, CacheDisposition.MISS)
        self.assertEqual(r2.cache_disposition, CacheDisposition.EXACT_HIT)
        self.assertEqual(r2.attempts, 0)
        self.assertEqual(r2.total_cost_usd, 0.0)
        self.assertEqual(adapter.call_count, 1)

        recorder.close()
        cache.close()
        store.close()

    def test_retry_and_fallback_records_all_attempt_costs(self) -> None:
        store = TraceStore(":memory:")
        recorder = AsyncTraceRecorder(store)
        adapter = MockProviderAdapter()
        adapter.inject_faults(
            [
                ProviderError("429", error_type="rate_limit", retryable=True),
                ProviderError("503", error_type="server_error", retryable=True),
                None,  # fallback succeeds
            ]
        )
        pol = FeaturePolicy(
            "f1",
            "v1",
            "mock",
            "gpt-4o",
            "p1",
            retry_budget=1,
            fallback_rules=(FallbackRule(provider="mock", model="gpt-4o-mini"),),
        )
        wrapper = FeatureWrapper(
            policy_selector=PolicySelector(None, {"f1": pol}),
            prompt_builder=_simple_prompt_builder(),
            adapters={"mock": adapter},
            recorder=recorder,
        )
        res = wrapper.execute(feature_id="f1", tenant_scope="t1", feature_input={"text": "retry me"})
        recorder.flush()
        self.assertEqual(res.status, TaskStatus.OK)
        self.assertEqual(res.attempts, 3)
        spans = [s for s in store.get_spans_for_task(res.task_id) if s.operation == "provider_call"]
        self.assertEqual(len(spans), 3)
        self.assertEqual(spans[2].model, "gpt-4o-mini")
        self.assertTrue(spans[2].retry_or_fallback_reason.startswith("fallback_"))
        recorder.close()
        store.close()

    def test_partial_stream_interrupt_after_visible_text_does_not_retry(self) -> None:
        store = TraceStore(":memory:")
        recorder = AsyncTraceRecorder(store)
        adapter = MockProviderAdapter(response_fn=lambda _r: "one two three four")
        adapter.inject_stream_disconnect_after(2)
        pol = FeaturePolicy("f1", "v1", "mock", "gpt-4o", "p1", retry_budget=2)
        wrapper = FeatureWrapper(
            policy_selector=PolicySelector(None, {"f1": pol}),
            prompt_builder=_simple_prompt_builder(),
            adapters={"mock": adapter},
            recorder=recorder,
        )
        chunks: list[str] = []
        with self.assertRaises(ProviderError):
            for ev in wrapper.stream(
                feature_id="f1",
                tenant_scope="t1",
                feature_input={"text": "stream"},
                task_id="t_stream_fail",
            ):
                if ev.kind == "visible_text":
                    chunks.append(ev.text)
        recorder.flush()
        self.assertEqual(len(chunks), 2)
        self.assertEqual(adapter.call_count, 1)  # MUST NOT retry after visible output delivered
        tasks = store.get_tasks(feature_id="f1")
        self.assertEqual(tasks[0].status, TaskStatus.PARTIAL_STREAM_ERROR)
        usages = store.get_usage_for_task("t_stream_fail")
        self.assertEqual(usages[0].usage_completeness, UsageCompleteness.INCOMPLETE)
        recorder.close()
        store.close()

    def test_telemetry_outage_does_not_break_request_path(self) -> None:
        store = TraceStore(":memory:")
        recorder = AsyncTraceRecorder(store)
        store.close()  # force telemetry write failures
        adapter = MockProviderAdapter()
        pol = FeaturePolicy("f1", "v1", "mock", "gpt-4o", "p1")
        wrapper = FeatureWrapper(
            policy_selector=PolicySelector(None, {"f1": pol}),
            prompt_builder=_simple_prompt_builder(),
            adapters={"mock": adapter},
            recorder=recorder,
        )
        res = wrapper.execute(feature_id="f1", tenant_scope="t1", feature_input={"text": "still works"})
        recorder.flush()
        self.assertEqual(res.status, TaskStatus.OK)
        self.assertGreater(recorder.error_count, 0)
        recorder.close()

    def test_streaming_deadline_exhausted_prevents_retry_and_marks_timeout(self) -> None:
        class SlowFailingStreamAdapter(MockProviderAdapter):
            def stream(self, request: AdapterRequest, *, timeout_s: float):
                self.call_count += 1
                time.sleep(0.015)  # exhausts 5ms deadline
                raise ProviderError("transient", error_type="server_error", retryable=True)

        store = TraceStore(":memory:")
        recorder = AsyncTraceRecorder(store)
        adapter = SlowFailingStreamAdapter()
        pol = FeaturePolicy("f1", "v1", "mock", "gpt-4o", "p1", deadline_ms=5, retry_budget=3)
        wrapper = FeatureWrapper(
            policy_selector=PolicySelector(None, {"f1": pol}),
            prompt_builder=_simple_prompt_builder(),
            adapters={"mock": adapter},
            recorder=recorder,
        )
        with self.assertRaises(ProviderError) as ctx:
            list(
                wrapper.stream(
                    feature_id="f1",
                    tenant_scope="t1",
                    feature_input={"text": "slow"},
                    task_id="t_stream_timeout",
                )
            )
        recorder.flush()
        self.assertEqual(ctx.exception.error_type, "timeout")
        self.assertEqual(adapter.call_count, 1)  # Must NOT start retry after deadline expired
        tasks = store.get_tasks(feature_id="f1")
        self.assertEqual(tasks[0].status, TaskStatus.TIMEOUT)
        recorder.close()
        store.close()

    def test_openai_and_anthropic_truncated_streams_fail_and_preserve_usage(self) -> None:
        class _FakeHTTPResp:
            def __init__(self, lines: list[bytes], headers: dict[str, str]) -> None:
                self._lines = lines
                self.headers = headers

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def __iter__(self):
                return iter(self._lines)

        # 1. OpenAI stream ends after 1 text chunk without [DONE] or finish_reason
        openai_lines = [
            b'data: {"id":"cmpl_1","model":"gpt-4o-2026","choices":[{"delta":{"content":"Half"}}]}\n',
        ]
        store = TraceStore(":memory:")
        recorder = AsyncTraceRecorder(store)
        oa = OpenAIAdapter(api_key="test-key")
        pol_oa = FeaturePolicy("f_oa", "v1", "openai", "gpt-4o", "p1", retry_budget=2)
        wrapper_oa = FeatureWrapper(
            policy_selector=PolicySelector(None, {"f_oa": pol_oa}),
            prompt_builder=_simple_prompt_builder(),
            adapters={"openai": oa},
            recorder=recorder,
        )
        with patch("urllib.request.urlopen", return_value=_FakeHTTPResp(openai_lines, {"x-request-id": "oa_req_1"})):
            chunks = []
            with self.assertRaises(ProviderError) as ctx:
                for ev in wrapper_oa.stream(
                    feature_id="f_oa",
                    tenant_scope="t1",
                    feature_input={"text": "hi"},
                    task_id="t_oa_trunc",
                ):
                    if ev.kind == "visible_text":
                        chunks.append(ev.text)
            self.assertEqual(chunks, ["Half"])
            self.assertEqual(ctx.exception.error_type, "disconnect")
        recorder.flush()
        self.assertEqual(store.get_tasks(feature_id="f_oa")[0].status, TaskStatus.PARTIAL_STREAM_ERROR)
        self.assertEqual(store.get_usage_for_task("t_oa_trunc")[0].usage_completeness, UsageCompleteness.UNKNOWN)

        # 2. Anthropic stream ends after message_start + 1 text_delta without message_stop
        anthropic_lines = [
            b'data: {"type":"message_start","message":{"model":"claude-3-5-sonnet-latest","usage":{"input_tokens":120,"cache_read_input_tokens":40}}}\n',
            b'data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"Partial"}}\n',
        ]
        ant = AnthropicAdapter(api_key="test-key")
        pol_ant = FeaturePolicy("f_ant", "v1", "anthropic", "claude-3-5-sonnet-latest", "p1", retry_budget=2)
        wrapper_ant = FeatureWrapper(
            policy_selector=PolicySelector(None, {"f_ant": pol_ant}),
            prompt_builder=_simple_prompt_builder(),
            adapters={"anthropic": ant},
            recorder=recorder,
        )
        with patch("urllib.request.urlopen", return_value=_FakeHTTPResp(anthropic_lines, {"request-id": "ant_req_1"})):
            chunks = []
            with self.assertRaises(ProviderError) as ctx:
                for ev in wrapper_ant.stream(
                    feature_id="f_ant",
                    tenant_scope="t1",
                    feature_input={"text": "hi"},
                    task_id="t_ant_trunc",
                ):
                    if ev.kind == "visible_text":
                        chunks.append(ev.text)
            self.assertEqual(chunks, ["Partial"])
            self.assertEqual(ctx.exception.error_type, "disconnect")
        recorder.flush()
        self.assertEqual(store.get_tasks(feature_id="f_ant")[0].status, TaskStatus.PARTIAL_STREAM_ERROR)
        ant_usage = store.get_usage_for_task("t_ant_trunc")[0]
        self.assertEqual(ant_usage.usage_completeness, UsageCompleteness.INCOMPLETE)
        self.assertEqual(ant_usage.input_tokens_ordinary, 120)
        self.assertEqual(ant_usage.input_tokens_cached_read, 40)

        recorder.close()
        store.close()


class DiagnosticsAndPilotTests(unittest.TestCase):
    def test_p99_only_reported_when_sample_supports_it(self) -> None:
        small = compute_distribution([float(i) for i in range(50)])
        self.assertIsNotNone(small.p50)
        self.assertIsNotNone(small.p95)
        self.assertIsNone(small.p99)

        large = compute_distribution([float(i) for i in range(100)])
        self.assertIsNotNone(large.p99)

    def test_zero_success_cohort_has_undefined_cost_per_success(self) -> None:
        store = TraceStore(":memory:")
        recorder = AsyncTraceRecorder(store)
        adapter = MockProviderAdapter()
        pol = FeaturePolicy("f1", "v1", "mock", "gpt-4o", "p1")
        wrapper = FeatureWrapper(
            policy_selector=PolicySelector(None, {"f1": pol}),
            prompt_builder=_simple_prompt_builder(),
            adapters={"mock": adapter},
            recorder=recorder,
        )
        res = wrapper.execute(feature_id="f1", tenant_scope="t1", feature_input={"text": "fail"})
        wrapper.record_outcome(
            task_id=res.task_id,
            outcome_definition="test",
            outcome_version="v1",
            label_source="reviewer",
            success=False,
        )
        recorder.flush()
        metrics = DiagnosticsEngine(store).cohort_metrics(feature_id="f1", policy_version="v1")
        self.assertEqual(metrics.successful_tasks, 0)
        self.assertIsNone(metrics.cost_per_successful_task_usd)
        recorder.close()
        store.close()

    def test_canary_evaluation_verdicts(self) -> None:
        # Default pilot is review-only (apply_decision=False) and identifies simulated traffic
        review_report = run_ticket_classifier_pilot()
        self.assertEqual(review_report.data_source, "simulated_mock")
        self.assertEqual(review_report.step5_canary_decision.verdict, CanaryVerdict.PROMOTE)
        self.assertFalse(review_report.step5_v1_report.applied)
        self.assertEqual(review_report.active_policy_after_decision, "v1_baseline_gpt4o")

        # Explicit apply_decision=True promotes the candidate and preserves previous approved policy
        report = run_ticket_classifier_pilot(apply_decision=True)
        self.assertTrue(report.step2_single_trace["outcome_success"])
        self.assertEqual(report.step3_baseline_metrics.task_count, 61)  # 1 from step 2 + 60 from step 3
        self.assertGreaterEqual(len(report.step3_bottlenecks), 1)
        self.assertEqual(len(report.step4_replay.candidates), 2)
        self.assertEqual(report.step5_canary_decision.verdict, CanaryVerdict.PROMOTE)
        self.assertTrue(report.step5_v1_report.applied)
        self.assertEqual(report.active_policy_after_decision, "v3_gpt4o_mini_prefix_cache")
        self.assertEqual(report.previous_approved_policy, "v1_baseline_gpt4o")

        # Verify HOLD_INCONCLUSIVE when min_samples_per_arm is not met
        strict_criteria = CanaryAcceptanceCriteria(min_samples_per_arm=500)
        hold_decision = evaluate_canary(
            report.step3_baseline_metrics,
            report.step4_replay.candidates[1].metrics,
            strict_criteria,
        )
        self.assertEqual(hold_decision.verdict, CanaryVerdict.HOLD_INCONCLUSIVE)

        # Verify REJECT_ROLLBACK when latency budget is impossibly tight
        tight_latency = CanaryAcceptanceCriteria(
            min_samples_per_arm=10,
            p95_latency_budget_ms=1.0,
        )
        reject_decision = evaluate_canary(
            report.step3_baseline_metrics,
            report.step4_replay.candidates[1].metrics,
            tight_latency,
        )
        self.assertEqual(reject_decision.verdict, CanaryVerdict.REJECT_ROLLBACK)

    def test_canary_holds_inconclusive_on_56_vs_64_zero_failure_sample(self) -> None:
        # 56/56 candidate vs 64/64 control still permits >2% quality loss at 95% one-sided confidence
        upper = newcombe_wilson_quality_loss_upper_bound(64, 64, 56, 56)
        self.assertGreater(upper, 0.02)

        def _cohort(ver: str, n: int, cost_per_task: float) -> CohortMetrics:
            dist = DistributionStats(sample_count=n, p50=150.0, p95=200.0, p99=None)
            return CohortMetrics(
                feature_id="ticket_classifier",
                policy_version=ver,
                experiment_arm="control" if ver == "v1" else "candidate",
                task_count=n,
                completed_tasks=n,
                error_tasks=0,
                labeled_outcomes=n,
                pending_outcomes=0,
                successful_tasks=n,
                outcome_coverage=1.0,
                success_rate=1.0,
                cost_complete_tasks=n,
                cost_coverage=1.0,
                total_cost_usd=n * cost_per_task,
                cost_per_successful_task_usd=cost_per_task,
                avg_attempts_per_task=1.0,
                retry_spend_usd=0.0,
                retry_spend_fraction=0.0,
                exact_cache_hits=0,
                exact_cache_hit_rate=0.0,
                cached_input_fraction=0.0,
                total_task_ms=dist,
                critical_path_ms=dist,
                ttfa_ms=dist,
                server_ttfc_ms=dist,
                pre_call_ms=DistributionStats(n, 20.0, 25.0, None),
                visible_gen_tok_per_s=DistributionStats(n, 50.0, 60.0, None),
                stage_median_ms={"provider_call": 130.0},
                quality_by_input_class={},
                median_input_tokens=380.0,
                rate_limit_or_retry_attempts=0,
            )

        decision = evaluate_canary(
            _cohort("v1", 64, 0.001),
            _cohort("v3", 56, 0.000034),
            CanaryAcceptanceCriteria(max_quality_loss=0.02, min_samples_per_arm=40),
        )
        self.assertEqual(decision.verdict, CanaryVerdict.HOLD_INCONCLUSIVE)

    def test_diagnostic_distinguishes_low_prefix_reuse_from_input_length_scaling(self) -> None:
        store = TraceStore(":memory:")
        diag = DiagnosticsEngine(store)

        # Case A: identical-length long prompts (no input-length variation)
        uniform_pairs = tuple((400, 250.0) for _ in range(20))
        uniform_metrics = CohortMetrics(
            feature_id="f1",
            policy_version="v1",
            experiment_arm="baseline",
            task_count=20,
            completed_tasks=20,
            error_tasks=0,
            labeled_outcomes=20,
            pending_outcomes=0,
            successful_tasks=20,
            outcome_coverage=1.0,
            success_rate=1.0,
            cost_complete_tasks=20,
            cost_coverage=1.0,
            total_cost_usd=0.02,
            cost_per_successful_task_usd=0.001,
            avg_attempts_per_task=1.0,
            retry_spend_usd=0.0,
            retry_spend_fraction=0.0,
            exact_cache_hits=0,
            exact_cache_hit_rate=0.0,
            cached_input_fraction=0.0,
            total_task_ms=DistributionStats(20, 300.0, 340.0, None),
            critical_path_ms=DistributionStats(20, 300.0, 340.0, None),
            ttfa_ms=DistributionStats(20, 250.0, 280.0, None),
            server_ttfc_ms=DistributionStats(20, 240.0, 270.0, None),
            pre_call_ms=DistributionStats(20, 10.0, 15.0, None),
            visible_gen_tok_per_s=DistributionStats(20, 50.0, 60.0, None),
            stage_median_ms={"provider_call": 290.0},
            quality_by_input_class={},
            median_input_tokens=400.0,
            rate_limit_or_retry_attempts=0,
            input_ttfa_pairs=uniform_pairs,
        )
        symptoms_uniform = [f.symptom for f in diag.diagnose_bottlenecks(uniform_metrics)]
        self.assertIn("Low prefix cache reuse on long prompts", symptoms_uniform)
        self.assertNotIn("First answer slows as input grows", symptoms_uniform)

        # Case B: distinct short vs long input bands where TTFA scales with input length
        varied_pairs = tuple([(150, 120.0)] * 8 + [(900, 320.0)] * 8)
        varied_metrics = CohortMetrics(
            **{**uniform_metrics.__dict__, "input_ttfa_pairs": varied_pairs}
        )
        symptoms_varied = [f.symptom for f in diag.diagnose_bottlenecks(varied_metrics)]
        self.assertIn("First answer slows as input grows", symptoms_varied)
        store.close()


if __name__ == "__main__":
    unittest.main()

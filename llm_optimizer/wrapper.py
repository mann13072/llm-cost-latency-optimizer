"""Server-side feature wrapper orchestrating policy, prompt, cache, execution, and tracing."""

from __future__ import annotations

import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator

from llm_optimizer.accounting import PriceBook, compute_usage_cost, normalize_provider_usage
from llm_optimizer.adapters.base import (
    AdapterRequest,
    AdapterResponse,
    ProviderAdapter,
    ProviderError,
    StreamEvent,
)
from llm_optimizer.cache import ExactCacheKey, ExactResponseCache
from llm_optimizer.guardrails import ExecutionGuardrails
from llm_optimizer.models import (
    CacheDisposition,
    FeaturePolicy,
    OutcomeRecord,
    SpanRecord,
    TaskRecord,
    TaskStatus,
    UsageCompleteness,
    UsageRecord,
)
from llm_optimizer.policy import PolicySelector
from llm_optimizer.prompts import BuiltPrompt, PromptBuilder
from llm_optimizer.store import AsyncTraceRecorder


@dataclass(frozen=True)
class TaskResult:
    """Result returned to the application backend from FeatureWrapper.execute()."""

    task_id: str
    feature_id: str
    policy_version: str
    experiment_arm: str
    output_text: str
    tool_calls: tuple[dict[str, Any], ...]
    cache_disposition: CacheDisposition
    attempts: int
    duration_ms: float
    total_cost_usd: float | None
    status: TaskStatus


@dataclass
class TaskClock:
    """Monotonic elapsed timer bound to one task, with optional simulated offset."""

    start_wall_ts: float = field(default_factory=time.time)
    start_perf: float = field(default_factory=time.perf_counter)
    simulated_offset_ms: float = 0.0
    simulated_only: bool = False

    def elapsed_ms(self) -> float:
        if self.simulated_only:
            return self.simulated_offset_ms
        return (time.perf_counter() - self.start_perf) * 1000.0 + self.simulated_offset_ms

    def advance_simulated_ms(self, delta_ms: float) -> None:
        self.simulated_offset_ms += max(0.0, delta_ms)


class FeatureWrapper:
    """Server-side wrapper around one application feature's model call."""

    def __init__(
        self,
        *,
        policy_selector: PolicySelector,
        prompt_builder: PromptBuilder,
        adapters: dict[str, ProviderAdapter],
        recorder: AsyncTraceRecorder,
        price_book: PriceBook | None = None,
        exact_cache: ExactResponseCache | None = None,
        guardrails: ExecutionGuardrails | None = None,
    ) -> None:
        self._policy_selector = policy_selector
        self._prompt_builder = prompt_builder
        self._adapters = adapters
        self._recorder = recorder
        self._price_book = price_book or PriceBook.default()
        self._exact_cache = exact_cache
        self._guardrails = guardrails

    @contextmanager
    def stage_span(
        self,
        *,
        task_id: str,
        clock: TaskClock,
        operation: str,
        parent_span_id: str | None = None,
        simulated_ms: float | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Iterator[str]:
        """Record an application stage (e.g., retrieval, tool call, postprocess) on a task."""
        span_id = f"sp_{uuid.uuid4().hex[:12]}"
        start_ms = clock.elapsed_ms()
        finish_reason = "ok"
        try:
            yield span_id
        except Exception:
            finish_reason = "error"
            raise
        finally:
            if simulated_ms is not None:
                clock.advance_simulated_ms(simulated_ms)
            end_ms = clock.elapsed_ms()
            self._recorder.emit_span(
                SpanRecord(
                    event_id=span_id,
                    task_id=task_id,
                    parent_span_id=parent_span_id,
                    attempt_id=None,
                    operation=operation,
                    provider=None,
                    model=None,
                    start_ms=round(start_ms, 3),
                    end_ms=round(end_ms, 3),
                    finish_reason=finish_reason,
                    metadata=dict(metadata or {}),
                )
            )

    def execute(
        self,
        *,
        feature_id: str,
        tenant_scope: str,
        feature_input: dict[str, Any],
        task_id: str | None = None,
        conversation_id: str | None = None,
        source_data_version: str | None = None,
        input_class: str | None = None,
        request_signals: dict[str, Any] | None = None,
        due_ts: float | None = None,
        start_ts: float | None = None,
        pre_call_hook: Callable[[str, TaskClock], dict[str, Any] | None] | None = None,
        post_call_hook: Callable[[str, TaskClock, str], str] | None = None,
    ) -> TaskResult:
        """Execute one feature task end-to-end with policy pinning, cache, retries, and tracing."""
        tid = task_id or f"task_{uuid.uuid4().hex[:12]}"
        clock = TaskClock(
            start_wall_ts=start_ts if start_ts is not None else time.time(),
            simulated_only=(start_ts is not None),
        )

        selected = self._policy_selector.select(
            feature_id,
            task_id=tid,
            conversation_id=conversation_id,
            request_signals=request_signals,
        )
        policy = selected.policy

        # Emit initial task record
        self._recorder.emit_task(
            TaskRecord(
                task_id=tid,
                feature_id=feature_id,
                tenant_scope=tenant_scope,
                policy_version=policy.policy_version,
                experiment_arm=selected.experiment_arm,
                start_ts=clock.start_wall_ts,
                end_ts=None,
                duration_ms=None,
                status=TaskStatus.OK,
                cache_disposition=CacheDisposition.DISABLED,
                conversation_id=conversation_id,
                input_class=input_class,
                canary_run_id=selected.canary_run_id,
                due_ts=due_ts,
            )
        )

        # Optional pre-call application stages (e.g., retrieval)
        effective_input = dict(feature_input)
        if pre_call_hook is not None:
            extra = pre_call_hook(tid, clock)
            if extra:
                effective_input.update(extra)

        # Build versioned prompt
        with self.stage_span(
            task_id=tid,
            clock=clock,
            operation="prompt_build",
            metadata={"prompt_version": policy.prompt_version},
        ):
            built = self._prompt_builder.build(
                policy.prompt_version,
                effective_input,
                native_prefix_cache=policy.cache_permissions.native_prefix_cache,
            )

        # Check exact-response cache if policy enables it
        cache_key: ExactCacheKey | None = None
        cache_disp = CacheDisposition.DISABLED
        if policy.cache_permissions.exact_response_cache and self._exact_cache is not None:
            cache_disp = CacheDisposition.MISS
            cache_key = ExactCacheKey(
                tenant_scope=tenant_scope,
                effective_input_hash=built.effective_input_hash,
                provider=policy.provider,
                model=policy.model,
                parameters=policy.parameters,
                prompt_version=built.prompt_version,
                tool_version=built.tool_version,
                max_output_tokens=policy.max_output_tokens,
                source_data_version=source_data_version,
            )
            with self.stage_span(task_id=tid, clock=clock, operation="exact_cache_lookup"):
                hit = self._exact_cache.get(cache_key)
            if hit is not None:
                output_text = hit.output_text
                if post_call_hook is not None:
                    output_text = post_call_hook(tid, clock, output_text)
                duration_ms = round(clock.elapsed_ms(), 3)
                self._recorder.emit_task(
                    TaskRecord(
                        task_id=tid,
                        feature_id=feature_id,
                        tenant_scope=tenant_scope,
                        policy_version=policy.policy_version,
                        experiment_arm=selected.experiment_arm,
                        start_ts=clock.start_wall_ts,
                        end_ts=time.time(),
                        duration_ms=duration_ms,
                        status=TaskStatus.OK,
                        cache_disposition=CacheDisposition.EXACT_HIT,
                        conversation_id=conversation_id,
                        input_class=input_class,
                    )
                )
                return TaskResult(
                    task_id=tid,
                    feature_id=feature_id,
                    policy_version=policy.policy_version,
                    experiment_arm=selected.experiment_arm,
                    output_text=output_text,
                    tool_calls=hit.tool_calls,
                    cache_disposition=CacheDisposition.EXACT_HIT,
                    attempts=0,
                    duration_ms=duration_ms,
                    total_cost_usd=0.0,
                    status=TaskStatus.OK,
                )

        # Execute provider call(s) with shared deadline, retry budget, and fallback rules
        response, attempts, total_cost, had_prefix_hit, final_status, used_fallback = (
            self._execute_with_retries(
                task_id=tid,
                clock=clock,
                policy=policy,
                built=built,
                effective_input=effective_input,
            )
        )

        if had_prefix_hit and cache_disp != CacheDisposition.EXACT_HIT:
            cache_disp = CacheDisposition.PREFIX_CACHE_HIT

        if response is None:
            duration_ms = round(clock.elapsed_ms(), 3)
            self._recorder.emit_task(
                TaskRecord(
                    task_id=tid,
                    feature_id=feature_id,
                    tenant_scope=tenant_scope,
                    policy_version=policy.policy_version,
                    experiment_arm=selected.experiment_arm,
                    start_ts=clock.start_wall_ts,
                    end_ts=time.time(),
                    duration_ms=duration_ms,
                    status=final_status,
                    cache_disposition=cache_disp,
                    conversation_id=conversation_id,
                    input_class=input_class,
                )
            )
            raise ProviderError(
                f"Task '{tid}' failed after {attempts} attempt(s) with status {final_status.value}.",
                error_type="timeout" if final_status == TaskStatus.TIMEOUT else "server_error",
                retryable=False,
            )

        output_text = response.output_text
        if cache_key is not None and self._exact_cache is not None and not used_fallback:
            self._exact_cache.put(
                cache_key,
                output_text,
                tool_calls=response.tool_calls,
                ttl_seconds=policy.cache_permissions.exact_cache_ttl_seconds,
            )

        if post_call_hook is not None:
            output_text = post_call_hook(tid, clock, output_text)

        duration_ms = round(clock.elapsed_ms(), 3)
        self._recorder.emit_task(
            TaskRecord(
                task_id=tid,
                feature_id=feature_id,
                tenant_scope=tenant_scope,
                policy_version=policy.policy_version,
                experiment_arm=selected.experiment_arm,
                start_ts=clock.start_wall_ts,
                end_ts=clock.start_wall_ts + duration_ms / 1000.0,
                duration_ms=duration_ms,
                status=TaskStatus.OK,
                cache_disposition=cache_disp,
                conversation_id=conversation_id,
                input_class=input_class,
                canary_run_id=selected.canary_run_id,
                due_ts=due_ts,
            )
        )
        return TaskResult(
            task_id=tid,
            feature_id=feature_id,
            policy_version=policy.policy_version,
            experiment_arm=selected.experiment_arm,
            output_text=output_text,
            tool_calls=response.tool_calls,
            cache_disposition=cache_disp,
            attempts=attempts,
            duration_ms=duration_ms,
            total_cost_usd=total_cost,
            status=TaskStatus.OK,
        )

    def _execute_with_retries(
        self,
        *,
        task_id: str,
        clock: TaskClock,
        policy: FeaturePolicy,
        built: BuiltPrompt,
        effective_input: dict[str, Any],
    ) -> tuple[AdapterResponse | None, int, float | None, bool, TaskStatus, bool]:
        # Build execution plan: primary attempts (1 + retry_budget), then fallback targets
        plan: list[tuple[str, str, str, str | None]] = []
        for idx in range(1 + max(0, policy.retry_budget)):
            reason = None if idx == 0 else f"retry_{idx}"
            plan.append((policy.provider, policy.model, policy.prompt_version, reason))

        attempts = 0
        total_cost: float | None = 0.0
        had_prefix_hit = False
        last_error_type: str | None = None

        def _run_attempt(
            provider_name: str,
            model_name: str,
            prompt_ver: str,
            retry_reason: str | None,
        ) -> tuple[AdapterResponse | None, float | None]:
            nonlocal attempts, total_cost, had_prefix_hit, last_error_type
            remaining_ms = policy.deadline_ms - clock.elapsed_ms()
            if remaining_ms <= 0:
                last_error_type = "timeout"
                return None, None

            adapter = self._adapters.get(provider_name)
            if adapter is None:
                raise KeyError(f"No provider adapter registered for '{provider_name}'")

            prompt_obj = (
                built
                if prompt_ver == built.prompt_version
                else self._prompt_builder.build(
                    prompt_ver,
                    effective_input,
                    native_prefix_cache=policy.cache_permissions.native_prefix_cache,
                )
            )
            req = AdapterRequest(
                model=model_name,
                messages=prompt_obj.messages,
                tools=prompt_obj.tools,
                max_output_tokens=policy.max_output_tokens,
                parameters=policy.parameters,
                native_prefix_cache=policy.cache_permissions.native_prefix_cache,
                prefix_hash=prompt_obj.prefix_hash,
                estimated_input_tokens=prompt_obj.estimated_input_tokens,
                estimated_prefix_tokens=prompt_obj.estimated_prefix_tokens,
            )

            attempts += 1
            attempt_id = f"att_{uuid.uuid4().hex[:12]}"
            span_id = f"sp_{uuid.uuid4().hex[:12]}"
            start_ms = clock.elapsed_ms()

            try:
                if self._guardrails is not None:
                    with self._guardrails.acquire_provider_slot(
                        provider_name,
                        feature_id=policy.feature_id,
                    ):
                        resp = adapter.invoke(req, timeout_s=max(0.001, remaining_ms / 1000.0))
                else:
                    resp = adapter.invoke(req, timeout_s=max(0.001, remaining_ms / 1000.0))
            except ProviderError as exc:
                end_ms = clock.elapsed_ms()
                last_error_type = exc.error_type
                self._recorder.emit_span(
                    SpanRecord(
                        event_id=span_id,
                        task_id=task_id,
                        parent_span_id=None,
                        attempt_id=attempt_id,
                        operation="provider_call",
                        provider=provider_name,
                        model=model_name,
                        start_ms=round(start_ms, 3),
                        end_ms=round(end_ms, 3),
                        finish_reason=exc.error_type,
                        retry_or_fallback_reason=retry_reason,
                        metadata={
                            "error": str(exc),
                            "estimated_input_tokens": prompt_obj.estimated_input_tokens,
                        },
                    )
                )
                usage_rec = self._build_usage_record(
                    task_id=task_id,
                    attempt_id=attempt_id,
                    provider=provider_name,
                    model=model_name,
                    raw_usage=exc.partial_usage,
                    provider_request_id=exc.provider_request_id,
                    model_revision=None,
                    price_version=policy.price_version,
                    partial=True,
                    observed_at=(
                        clock.start_wall_ts + end_ms / 1000.0
                        if clock.simulated_only
                        else time.time()
                    ),
                )
                self._recorder.emit_usage(usage_rec)
                if usage_rec.cost_usd is None:
                    total_cost = None
                elif total_cost is not None:
                    total_cost += usage_rec.cost_usd
                return None, usage_rec.cost_usd

            if resp.simulated_total_ms is not None:
                clock.advance_simulated_ms(resp.simulated_total_ms)
                end_ms = start_ms + resp.simulated_total_ms
                server_ttfc_ms = resp.simulated_ttfc_ms
                ttfa_ms = start_ms + (resp.simulated_ttfc_ms or 0.0)
                last_visible_ms = start_ms + (resp.simulated_last_visible_ms or resp.simulated_total_ms)
            else:
                end_ms = clock.elapsed_ms()
                server_ttfc_ms = end_ms - start_ms
                ttfa_ms = end_ms
                last_visible_ms = end_ms

            usage_rec = self._build_usage_record(
                task_id=task_id,
                attempt_id=attempt_id,
                provider=provider_name,
                model=model_name,
                raw_usage=resp.raw_usage,
                provider_request_id=resp.provider_request_id,
                model_revision=resp.model_revision,
                price_version=policy.price_version,
                partial=False,
                observed_at=(
                    clock.start_wall_ts + end_ms / 1000.0
                    if clock.simulated_only
                    else time.time()
                ),
            )
            if (usage_rec.input_tokens_cached_read or 0) > 0:
                had_prefix_hit = True
            if usage_rec.cost_usd is None:
                total_cost = None
            elif total_cost is not None:
                total_cost += usage_rec.cost_usd

            self._recorder.emit_span(
                SpanRecord(
                    event_id=span_id,
                    task_id=task_id,
                    parent_span_id=None,
                    attempt_id=attempt_id,
                    operation="provider_call",
                    provider=provider_name,
                    model=model_name,
                    start_ms=round(start_ms, 3),
                    end_ms=round(end_ms, 3),
                    ttfa_ms=round(ttfa_ms, 3),
                    server_ttfc_ms=round(server_ttfc_ms, 3) if server_ttfc_ms is not None else None,
                    last_visible_ms=round(last_visible_ms, 3),
                    visible_output_tokens=resp.visible_output_tokens,
                    hidden_reasoning_tokens=resp.hidden_reasoning_tokens,
                    tool_output_tokens=resp.tool_output_tokens,
                    finish_reason=resp.finish_reason,
                    retry_or_fallback_reason=retry_reason,
                    metadata={
                        "estimated_input_tokens": prompt_obj.estimated_input_tokens,
                        "prefix_hash": prompt_obj.prefix_hash,
                    },
                )
            )
            self._recorder.emit_usage(usage_rec)
            return resp, usage_rec.cost_usd

        # Run primary + retries
        for provider_name, model_name, prompt_ver, reason in plan:
            resp, _attempt_cost = _run_attempt(provider_name, model_name, prompt_ver, reason)
            if resp is not None:
                return resp, attempts, total_cost, had_prefix_hit, TaskStatus.OK, False
            if last_error_type == "bad_request" or last_error_type == "auth_error":
                break

        # Run eligible fallback rules with atomic pre-dispatch budget reservation & per-attempt reconciliation
        for rule in policy.fallback_rules:
            if last_error_type and last_error_type not in rule.on_errors:
                continue
            reserved = 0.0
            if self._guardrails is not None:
                est_cost = self._estimate_max_attempt_cost(
                    provider=rule.provider,
                    model=rule.model,
                    price_version=policy.price_version,
                    estimated_input_tokens=built.estimated_input_tokens,
                    max_output_tokens=policy.max_output_tokens,
                )
                reserved = self._guardrails.reserve_fallback_budget(policy.feature_id, est_cost)
            attempt_cost: float | None = None
            try:
                resp, attempt_cost = _run_attempt(
                    rule.provider,
                    rule.model,
                    rule.prompt_version or policy.prompt_version,
                    f"fallback_after_{last_error_type or 'error'}",
                )
            finally:
                if self._guardrails is not None:
                    self._guardrails.reconcile_fallback_reservation(
                        policy.feature_id, reserved, attempt_cost
                    )
            if resp is not None:
                return resp, attempts, total_cost, had_prefix_hit, TaskStatus.OK, True

        status = TaskStatus.TIMEOUT if last_error_type == "timeout" else TaskStatus.ERROR
        return None, attempts, total_cost, had_prefix_hit, status, False

    def stream(
        self,
        *,
        feature_id: str,
        tenant_scope: str,
        feature_input: dict[str, Any],
        task_id: str | None = None,
        conversation_id: str | None = None,
        input_class: str | None = None,
        request_signals: dict[str, Any] | None = None,
        due_ts: float | None = None,
        idempotency_key: str | None = None,
        allow_tool_replay_with_idempotency_key: bool = False,
    ) -> Iterator[StreamEvent]:
        """Execute a streaming feature call with TTFA instrumentation and side-effect safety.

        If the provider fails BEFORE any actionable output (visible_text or tool_event) is
        delivered, retries up to retry_budget while deadline permits. Once visible_text has
        been delivered, never retries. Once a tool_event has been delivered, retries ONLY if
        the caller explicitly provides an idempotency_key and sets
        allow_tool_replay_with_idempotency_key=True.
        """
        tid = task_id or f"task_{uuid.uuid4().hex[:12]}"
        clock = TaskClock()
        selected = self._policy_selector.select(
            feature_id,
            task_id=tid,
            conversation_id=conversation_id,
            request_signals=request_signals,
        )
        policy = selected.policy

        self._recorder.emit_task(
            TaskRecord(
                task_id=tid,
                feature_id=feature_id,
                tenant_scope=tenant_scope,
                policy_version=policy.policy_version,
                experiment_arm=selected.experiment_arm,
                start_ts=clock.start_wall_ts,
                end_ts=None,
                duration_ms=None,
                status=TaskStatus.OK,
                cache_disposition=CacheDisposition.DISABLED,
                conversation_id=conversation_id,
                input_class=input_class,
                canary_run_id=selected.canary_run_id,
                due_ts=due_ts,
            )
        )

        with self.stage_span(task_id=tid, clock=clock, operation="prompt_build"):
            built = self._prompt_builder.build(
                policy.prompt_version,
                feature_input,
                native_prefix_cache=policy.cache_permissions.native_prefix_cache,
            )

        adapter = self._adapters[policy.provider]
        req = AdapterRequest(
            model=policy.model,
            messages=built.messages,
            tools=built.tools,
            max_output_tokens=policy.max_output_tokens,
            parameters=policy.parameters,
            native_prefix_cache=policy.cache_permissions.native_prefix_cache,
            prefix_hash=built.prefix_hash,
            estimated_input_tokens=built.estimated_input_tokens,
            estimated_prefix_tokens=built.estimated_prefix_tokens,
        )

        max_attempts = 1 + max(0, policy.retry_budget)
        for attempt_idx in range(max_attempts):
            remaining_ms = policy.deadline_ms - clock.elapsed_ms()
            if remaining_ms <= 0:
                self._recorder.emit_task(
                    TaskRecord(
                        task_id=tid,
                        feature_id=feature_id,
                        tenant_scope=tenant_scope,
                        policy_version=policy.policy_version,
                        experiment_arm=selected.experiment_arm,
                        start_ts=clock.start_wall_ts,
                        end_ts=time.time(),
                        duration_ms=round(clock.elapsed_ms(), 3),
                        status=TaskStatus.TIMEOUT,
                        cache_disposition=CacheDisposition.DISABLED,
                        conversation_id=conversation_id,
                        input_class=input_class,
                    )
                )
                raise ProviderError(
                    f"Streaming task '{tid}' deadline ({policy.deadline_ms}ms) exhausted before attempt {attempt_idx + 1}.",
                    error_type="timeout",
                    retryable=False,
                )

            attempt_id = f"att_{uuid.uuid4().hex[:12]}"
            span_id = f"sp_{uuid.uuid4().hex[:12]}"
            start_ms = clock.elapsed_ms()
            first_visible_ms: float | None = None
            last_visible_ms: float | None = None
            visible_tokens = 0
            tool_events_count = 0
            empty_chunks_count = 0
            raw_usage: dict[str, Any] | None = None
            provider_req_id: str | None = None
            model_rev: str | None = None
            finish_reason: str | None = None
            retry_reason = None if attempt_idx == 0 else f"retry_{attempt_idx}"

            remaining_s = remaining_ms / 1000.0
            try:
                if self._guardrails is not None:
                    with self._guardrails.acquire_provider_slot(
                        policy.provider,
                        feature_id=policy.feature_id,
                    ):
                        for event in adapter.stream(req, timeout_s=remaining_s):
                            if event.provider_request_id:
                                provider_req_id = event.provider_request_id
                            if event.model_revision:
                                model_rev = event.model_revision
                            if event.kind == "visible_text" and event.text:
                                now_ms = clock.elapsed_ms()
                                if first_visible_ms is None:
                                    first_visible_ms = now_ms
                                last_visible_ms = now_ms
                                visible_tokens += event.token_count or max(1, len(event.text.split()))
                            elif event.kind == "tool_event":
                                tool_events_count += 1
                                if idempotency_key and event.tool_event is not None:
                                    event = StreamEvent(
                                        kind=event.kind,
                                        text=event.text,
                                        tool_event={**event.tool_event, "idempotency_key": idempotency_key},
                                        raw_usage=event.raw_usage,
                                        finish_reason=event.finish_reason,
                                        provider_request_id=event.provider_request_id,
                                        model_revision=event.model_revision,
                                        token_count=event.token_count,
                                    )
                            elif event.kind == "empty_chunk":
                                empty_chunks_count += 1
                            elif event.kind == "usage" and event.raw_usage:
                                raw_usage = event.raw_usage
                            elif event.kind == "done":
                                finish_reason = event.finish_reason
                            yield event
                else:
                    for event in adapter.stream(req, timeout_s=remaining_s):
                        if event.provider_request_id:
                            provider_req_id = event.provider_request_id
                        if event.model_revision:
                            model_rev = event.model_revision
                        if event.kind == "visible_text" and event.text:
                            now_ms = clock.elapsed_ms()
                            if first_visible_ms is None:
                                first_visible_ms = now_ms
                            last_visible_ms = now_ms
                            visible_tokens += event.token_count or max(1, len(event.text.split()))
                        elif event.kind == "tool_event":
                            tool_events_count += 1
                            if idempotency_key and event.tool_event is not None:
                                event = StreamEvent(
                                    kind=event.kind,
                                    text=event.text,
                                    tool_event={**event.tool_event, "idempotency_key": idempotency_key},
                                    raw_usage=event.raw_usage,
                                    finish_reason=event.finish_reason,
                                    provider_request_id=event.provider_request_id,
                                    model_revision=event.model_revision,
                                    token_count=event.token_count,
                                )
                        elif event.kind == "empty_chunk":
                            empty_chunks_count += 1
                        elif event.kind == "usage" and event.raw_usage:
                            raw_usage = event.raw_usage
                        elif event.kind == "done":
                            finish_reason = event.finish_reason
                        yield event
            except ProviderError as exc:
                end_ms = clock.elapsed_ms()
                delivered_visible = first_visible_ms is not None
                delivered_tool = tool_events_count > 0
                can_replay_tool = (
                    delivered_tool
                    and not delivered_visible
                    and allow_tool_replay_with_idempotency_key
                    and bool(idempotency_key)
                )
                blocked_by_actionable = delivered_visible or (delivered_tool and not can_replay_tool)
                self._recorder.emit_span(
                    SpanRecord(
                        event_id=span_id,
                        task_id=tid,
                        parent_span_id=None,
                        attempt_id=attempt_id,
                        operation="provider_stream",
                        provider=policy.provider,
                        model=policy.model,
                        start_ms=round(start_ms, 3),
                        end_ms=round(end_ms, 3),
                        ttfa_ms=round(first_visible_ms, 3) if first_visible_ms is not None else None,
                        server_ttfc_ms=(
                            round(first_visible_ms - start_ms, 3) if first_visible_ms is not None else None
                        ),
                        last_visible_ms=round(last_visible_ms, 3) if last_visible_ms is not None else None,
                        visible_output_tokens=visible_tokens if delivered_visible else None,
                        finish_reason=exc.error_type,
                        retry_or_fallback_reason=retry_reason,
                        metadata={
                            "partial_stream_interrupted": blocked_by_actionable,
                            "delivered_tool_event": delivered_tool,
                            "idempotency_key_present": bool(idempotency_key),
                            "tool_events_count": tool_events_count,
                            "empty_chunks_count": empty_chunks_count,
                        },
                    )
                )
                usage_rec = self._build_usage_record(
                    task_id=tid,
                    attempt_id=attempt_id,
                    provider=policy.provider,
                    model=policy.model,
                    raw_usage=exc.partial_usage or raw_usage,
                    provider_request_id=exc.provider_request_id or provider_req_id,
                    model_revision=model_rev,
                    price_version=policy.price_version,
                    partial=True,
                    observed_at=(
                        clock.start_wall_ts + end_ms / 1000.0
                        if clock.simulated_only
                        else time.time()
                    ),
                )
                self._recorder.emit_usage(usage_rec)

                if blocked_by_actionable or not exc.retryable or attempt_idx + 1 >= max_attempts:
                    final_status = (
                        TaskStatus.PARTIAL_STREAM_ERROR if blocked_by_actionable else TaskStatus.ERROR
                    )
                    self._recorder.emit_task(
                        TaskRecord(
                            task_id=tid,
                            feature_id=feature_id,
                            tenant_scope=tenant_scope,
                            policy_version=policy.policy_version,
                            experiment_arm=selected.experiment_arm,
                            start_ts=clock.start_wall_ts,
                            end_ts=time.time(),
                            duration_ms=round(clock.elapsed_ms(), 3),
                            status=final_status,
                            cache_disposition=CacheDisposition.DISABLED,
                            conversation_id=conversation_id,
                            input_class=input_class,
                            canary_run_id=selected.canary_run_id,
                        )
                    )
                    raise
                # Retry permitted (no actionable event delivered, or idempotent tool replay explicitly enabled)
                continue

            # Completed stream successfully
            end_ms = clock.elapsed_ms()
            self._recorder.emit_span(
                SpanRecord(
                    event_id=span_id,
                    task_id=tid,
                    parent_span_id=None,
                    attempt_id=attempt_id,
                    operation="provider_stream",
                    provider=policy.provider,
                    model=policy.model,
                    start_ms=round(start_ms, 3),
                    end_ms=round(end_ms, 3),
                    ttfa_ms=round(first_visible_ms, 3) if first_visible_ms is not None else None,
                    server_ttfc_ms=(
                        round(first_visible_ms - start_ms, 3) if first_visible_ms is not None else None
                    ),
                    last_visible_ms=round(last_visible_ms, 3) if last_visible_ms is not None else None,
                    visible_output_tokens=visible_tokens,
                    finish_reason=finish_reason or "stop",
                    retry_or_fallback_reason=retry_reason,
                    metadata={
                        "tool_events_count": tool_events_count,
                        "empty_chunks_count": empty_chunks_count,
                    },
                )
            )
            usage_rec = self._build_usage_record(
                task_id=tid,
                attempt_id=attempt_id,
                provider=policy.provider,
                model=policy.model,
                raw_usage=raw_usage,
                provider_request_id=provider_req_id,
                model_revision=model_rev,
                price_version=policy.price_version,
                partial=False,
                observed_at=(
                    clock.start_wall_ts + end_ms / 1000.0
                    if clock.simulated_only
                    else time.time()
                ),
            )
            self._recorder.emit_usage(usage_rec)
            cache_disp = (
                CacheDisposition.PREFIX_CACHE_HIT
                if (usage_rec.input_tokens_cached_read or 0) > 0
                else CacheDisposition.DISABLED
            )
            self._recorder.emit_task(
                TaskRecord(
                    task_id=tid,
                    feature_id=feature_id,
                    tenant_scope=tenant_scope,
                    policy_version=policy.policy_version,
                    experiment_arm=selected.experiment_arm,
                    start_ts=clock.start_wall_ts,
                    end_ts=time.time(),
                    duration_ms=round(clock.elapsed_ms(), 3),
                    status=TaskStatus.OK,
                    cache_disposition=cache_disp,
                    conversation_id=conversation_id,
                    input_class=input_class,
                )
            )
            return

    def record_outcome(
        self,
        *,
        task_id: str,
        outcome_definition: str,
        outcome_version: str,
        label_source: str,
        success: bool | None,
        metadata: dict[str, Any] | None = None,
        event_id: str | None = None,
        observed_at: float | None = None,
    ) -> OutcomeRecord:
        """Record a quality outcome (or pending outcome when success=None) for a task."""
        record = OutcomeRecord(
            event_id=event_id or f"out_{uuid.uuid4().hex[:12]}",
            task_id=task_id,
            outcome_definition=outcome_definition,
            outcome_version=outcome_version,
            label_source=label_source,
            success=success,
            observed_at=time.time() if observed_at is None else observed_at,
            metadata=dict(metadata or {}),
        )
        self._recorder.emit_outcome(record)
        return record

    def _estimate_max_attempt_cost(
        self,
        *,
        provider: str,
        model: str,
        price_version: str,
        estimated_input_tokens: int,
        max_output_tokens: int,
    ) -> float:
        pricing = self._price_book.get(price_version, provider, model)
        if pricing is None:
            return 0.0
        in_cost = (max(1, estimated_input_tokens) / 1_000_000.0) * pricing.input_ordinary_per_1m
        out_cost = (max(1, max_output_tokens) / 1_000_000.0) * pricing.output_per_1m
        return in_cost + out_cost + pricing.serving_overhead_per_request_usd

    def _build_usage_record(
        self,
        *,
        task_id: str,
        attempt_id: str,
        provider: str,
        model: str,
        raw_usage: dict[str, Any] | None,
        provider_request_id: str | None,
        model_revision: str | None,
        price_version: str,
        partial: bool,
        observed_at: float | None = None,
    ) -> UsageRecord:
        normalized = normalize_provider_usage(provider, raw_usage, partial=partial)
        pricing = self._price_book.get(price_version, provider, model)
        cost_usd, completeness = compute_usage_cost(normalized, pricing)
        return UsageRecord(
            event_id=f"usg_{uuid.uuid4().hex[:12]}",
            attempt_id=attempt_id,
            task_id=task_id,
            provider=provider,
            model=model,
            provider_request_id=provider_request_id,
            model_revision=model_revision,
            input_tokens_ordinary=normalized.input_tokens_ordinary,
            input_tokens_cached_read=normalized.input_tokens_cached_read,
            input_tokens_cache_write=normalized.input_tokens_cache_write,
            output_tokens=normalized.output_tokens,
            hidden_reasoning_tokens=normalized.hidden_reasoning_tokens,
            billed_units=dict(raw_usage or {}),
            cost_usd=cost_usd,
            currency=pricing.currency if pricing else "USD",
            price_version=price_version,
            usage_completeness=completeness if pricing else UsageCompleteness.UNKNOWN,
            observed_at=observed_at,
        )

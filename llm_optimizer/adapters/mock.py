"""Deterministic mock provider adapter for offline pilots, replay, and tests."""

from __future__ import annotations

import hashlib
import time
import uuid
from dataclasses import dataclass
from typing import Callable, Iterator

from llm_optimizer.adapters.base import (
    AdapterRequest,
    AdapterResponse,
    ProviderAdapter,
    ProviderError,
    StreamEvent,
)
from llm_optimizer.models import ProviderCapabilities


@dataclass(frozen=True)
class MockModelProfile:
    """Latency, token, and behavior profile for a simulated model."""

    model: str
    model_revision: str
    base_ttfc_ms: float
    ms_per_uncached_input_token: float
    ms_per_cached_input_token: float
    ms_per_output_token: float
    default_output_tokens: int = 16


class MockProviderAdapter(ProviderAdapter):
    """Deterministic simulated provider supporting prefix caching, streaming, and fault injection."""

    def __init__(
        self,
        *,
        profiles: dict[str, MockModelProfile] | None = None,
        response_fn: Callable[[AdapterRequest], str] | None = None,
        simulate_timing_without_sleep: bool = True,
        capabilities: ProviderCapabilities | None = None,
    ) -> None:
        self._profiles = profiles or {
            "gpt-4o": MockModelProfile(
                model="gpt-4o",
                model_revision="gpt-4o-2026-01",
                base_ttfc_ms=180.0,
                ms_per_uncached_input_token=0.22,
                ms_per_cached_input_token=0.04,
                ms_per_output_token=14.0,
                default_output_tokens=18,
            ),
            "gpt-4o-mini": MockModelProfile(
                model="gpt-4o-mini",
                model_revision="gpt-4o-mini-2026-01",
                base_ttfc_ms=95.0,
                ms_per_uncached_input_token=0.10,
                ms_per_cached_input_token=0.02,
                ms_per_output_token=6.0,
                default_output_tokens=16,
            ),
        }
        self._response_fn = response_fn or self._default_response
        self._simulate_without_sleep = simulate_timing_without_sleep
        self._capabilities = capabilities or ProviderCapabilities(
            streaming=True,
            tool_calls=True,
            cached_token_reporting=True,
            prefix_cache_writes=True,
        )
        self._warm_prefixes: set[tuple[str, str]] = set()
        self._fault_queue: list[ProviderError | None] = []
        self._stream_disconnect_after_chunks: int | None = None
        self._drop_usage_next: bool = False
        self.call_count: int = 0

    @property
    def name(self) -> str:
        return "mock"

    @property
    def capabilities(self) -> ProviderCapabilities:
        return self._capabilities

    def inject_faults(self, faults: list[ProviderError | None]) -> None:
        """Queue faults (or None for success) consumed one per attempt."""
        self._fault_queue.extend(faults)

    def inject_stream_disconnect_after(self, visible_chunks: int | None) -> None:
        """Force the next stream call to disconnect after N visible text chunks."""
        self._stream_disconnect_after_chunks = visible_chunks

    def drop_usage_on_next_call(self) -> None:
        """Force the next call to omit usage (simulates incomplete accounting)."""
        self._drop_usage_next = True

    def reset_prefix_cache(self) -> None:
        self._warm_prefixes.clear()

    def _default_response(self, request: AdapterRequest) -> str:
        last_user = next((m.content for m in reversed(request.messages) if m.role == "user"), "")
        return f"mock:{request.model}:{last_user[:40]}"

    def _deterministic_jitter(self, request: AdapterRequest) -> float:
        digest = hashlib.sha256(
            f"{request.model}:{request.prefix_hash}:{self.call_count}".encode("utf-8")
        ).digest()
        val = int.from_bytes(digest[:4], "big") / float(1 << 32)
        return 0.85 + 0.35 * val  # 0.85x to 1.20x

    def _compute_tokens_and_timing(
        self, request: AdapterRequest, output_text: str
    ) -> tuple[dict[str, int], float, float, int]:
        profile = self._profiles.get(
            request.model,
            MockModelProfile(
                model=request.model,
                model_revision=f"{request.model}-sim",
                base_ttfc_ms=120.0,
                ms_per_uncached_input_token=0.15,
                ms_per_cached_input_token=0.03,
                ms_per_output_token=10.0,
            ),
        )
        total_in = max(1, request.estimated_input_tokens)
        prefix_in = min(total_in, request.estimated_prefix_tokens)

        cached_read = 0
        cache_write = 0
        ordinary_in = total_in

        if request.native_prefix_cache and prefix_in >= 64:
            key = (request.model, request.prefix_hash)
            if key in self._warm_prefixes:
                cached_read = prefix_in
                ordinary_in = max(0, total_in - cached_read)
            else:
                self._warm_prefixes.add(key)
                cache_write = prefix_in
                ordinary_in = max(0, total_in - cache_write)

        out_tokens = min(
            request.max_output_tokens,
            max(1, (len(output_text) + 3) // 4),
        )
        jitter = self._deterministic_jitter(request)
        ttfc_ms = (
            profile.base_ttfc_ms
            + (ordinary_in + cache_write) * profile.ms_per_uncached_input_token
            + cached_read * profile.ms_per_cached_input_token
        ) * jitter
        gen_ms = max(1.0, (out_tokens - 1) * profile.ms_per_output_token * jitter)
        total_ms = ttfc_ms + gen_ms

        raw_usage = {
            "input_tokens_ordinary": ordinary_in,
            "input_tokens_cached_read": cached_read,
            "input_tokens_cache_write": cache_write,
            "output_tokens": out_tokens,
            "hidden_reasoning_tokens": 0,
        }
        return raw_usage, round(ttfc_ms, 3), round(total_ms, 3), out_tokens

    def invoke(self, request: AdapterRequest, *, timeout_s: float) -> AdapterResponse:
        self.call_count += 1
        req_id = f"mock_req_{uuid.uuid4().hex[:12]}"

        if self._fault_queue:
            fault = self._fault_queue.pop(0)
            if fault is not None:
                raise fault

        output_text = self._response_fn(request)
        raw_usage, ttfc_ms, total_ms, out_tokens = self._compute_tokens_and_timing(request, output_text)

        if total_ms > timeout_s * 1000.0 and not self._simulate_without_sleep:
            raise ProviderError(
                f"Mock provider exceeded deadline {timeout_s:.3f}s",
                error_type="timeout",
                retryable=True,
                provider_request_id=req_id,
            )
        if total_ms > timeout_s * 1000.0:
            raise ProviderError(
                f"Mock simulated latency {total_ms:.1f}ms exceeded deadline {timeout_s*1000:.1f}ms",
                error_type="timeout",
                retryable=True,
                provider_request_id=req_id,
            )

        if not self._simulate_without_sleep:
            time.sleep(min(total_ms / 1000.0, 0.05))

        usage_payload: dict[str, int] | None = raw_usage
        if self._drop_usage_next:
            self._drop_usage_next = False
            usage_payload = None

        profile = self._profiles.get(request.model)
        return AdapterResponse(
            output_text=output_text,
            finish_reason="stop",
            raw_usage=usage_payload,
            provider_request_id=req_id,
            model_revision=profile.model_revision if profile else f"{request.model}-sim",
            visible_output_tokens=out_tokens,
            hidden_reasoning_tokens=0,
            tool_output_tokens=0,
            simulated_ttfc_ms=ttfc_ms if self._simulate_without_sleep else None,
            simulated_total_ms=total_ms if self._simulate_without_sleep else None,
            simulated_last_visible_ms=total_ms if self._simulate_without_sleep else None,
        )

    def stream(self, request: AdapterRequest, *, timeout_s: float) -> Iterator[StreamEvent]:
        self.call_count += 1
        req_id = f"mock_req_{uuid.uuid4().hex[:12]}"
        profile = self._profiles.get(request.model)
        rev = profile.model_revision if profile else f"{request.model}-sim"

        if self._fault_queue:
            fault = self._fault_queue.pop(0)
            if fault is not None:
                raise fault

        output_text = self._response_fn(request)
        raw_usage, _ttfc_ms, _total_ms, out_tokens = self._compute_tokens_and_timing(request, output_text)

        # Emit header and empty chunk first to verify they are NOT counted as visible answer text
        yield StreamEvent(kind="header", provider_request_id=req_id, model_revision=rev)
        yield StreamEvent(kind="empty_chunk", text="")

        words = output_text.split(" ")
        disconnect_after = self._stream_disconnect_after_chunks
        self._stream_disconnect_after_chunks = None

        emitted = 0
        for idx, word in enumerate(words):
            chunk = word if idx == 0 else f" {word}"
            if not self._simulate_without_sleep:
                time.sleep(0.002)
            emitted += 1
            yield StreamEvent(kind="visible_text", text=chunk, token_count=1)
            if disconnect_after is not None and emitted >= disconnect_after:
                partial_usage = {
                    "input_tokens_ordinary": raw_usage["input_tokens_ordinary"],
                    "input_tokens_cached_read": raw_usage["input_tokens_cached_read"],
                    "input_tokens_cache_write": raw_usage["input_tokens_cache_write"],
                    "output_tokens": emitted,
                    "hidden_reasoning_tokens": 0,
                }
                raise ProviderError(
                    "Simulated mid-stream provider disconnect",
                    error_type="disconnect",
                    retryable=True,
                    partial_usage=partial_usage,
                    provider_request_id=req_id,
                )

        if not self._drop_usage_next:
            yield StreamEvent(
                kind="usage",
                raw_usage=raw_usage,
                provider_request_id=req_id,
                model_revision=rev,
            )
        else:
            self._drop_usage_next = False

        yield StreamEvent(kind="done", finish_reason="stop", provider_request_id=req_id, model_revision=rev)

"""Versioned pricing, non-overlapping usage normalization, and critical-path math."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from llm_optimizer.models import SpanRecord, UsageCompleteness


@dataclass(frozen=True)
class ModelPricing:
    """Versioned pricing rates in USD per 1M tokens plus optional serving overhead."""

    provider: str
    model: str
    price_version: str
    input_ordinary_per_1m: float
    input_cached_read_per_1m: float
    input_cache_write_per_1m: float
    output_per_1m: float
    hidden_reasoning_per_1m: float | None = None
    serving_overhead_per_request_usd: float = 0.0
    currency: str = "USD"


class PriceBook:
    """Registry of versioned model pricing tables."""

    def __init__(self, entries: list[ModelPricing] | None = None) -> None:
        self._rates: dict[tuple[str, str, str], ModelPricing] = {}
        for entry in entries or []:
            self.register(entry)

    def register(self, pricing: ModelPricing) -> None:
        key = (pricing.price_version, pricing.provider, pricing.model)
        self._rates[key] = pricing

    def get(self, price_version: str, provider: str, model: str) -> ModelPricing | None:
        return self._rates.get((price_version, provider, model))

    @classmethod
    def default(cls) -> "PriceBook":
        """Default reference price book for pilot, OpenAI, and Anthropic models."""
        return cls(
            [
                # OpenAI & mock equivalents (reference USD / 1M tokens)
                ModelPricing(
                    provider="mock",
                    model="gpt-4o",
                    price_version="v1",
                    input_ordinary_per_1m=2.50,
                    input_cached_read_per_1m=1.25,
                    input_cache_write_per_1m=2.50,
                    output_per_1m=10.00,
                ),
                ModelPricing(
                    provider="mock",
                    model="gpt-4o-mini",
                    price_version="v1",
                    input_ordinary_per_1m=0.15,
                    input_cached_read_per_1m=0.075,
                    input_cache_write_per_1m=0.15,
                    output_per_1m=0.60,
                ),
                ModelPricing(
                    provider="openai",
                    model="gpt-4o",
                    price_version="v1",
                    input_ordinary_per_1m=2.50,
                    input_cached_read_per_1m=1.25,
                    input_cache_write_per_1m=2.50,
                    output_per_1m=10.00,
                ),
                ModelPricing(
                    provider="openai",
                    model="gpt-4o-mini",
                    price_version="v1",
                    input_ordinary_per_1m=0.15,
                    input_cached_read_per_1m=0.075,
                    input_cache_write_per_1m=0.15,
                    output_per_1m=0.60,
                ),
                ModelPricing(
                    provider="anthropic",
                    model="claude-3-5-sonnet-latest",
                    price_version="v1",
                    input_ordinary_per_1m=3.00,
                    input_cached_read_per_1m=0.30,
                    input_cache_write_per_1m=3.75,
                    output_per_1m=15.00,
                ),
                ModelPricing(
                    provider="anthropic",
                    model="claude-3-5-haiku-latest",
                    price_version="v1",
                    input_ordinary_per_1m=0.80,
                    input_cached_read_per_1m=0.08,
                    input_cache_write_per_1m=1.00,
                    output_per_1m=4.00,
                ),
            ]
        )


@dataclass(frozen=True)
class NormalizedUsage:
    """Non-overlapping token counts with unknown fields preserved as None."""

    input_tokens_ordinary: int | None
    input_tokens_cached_read: int | None
    input_tokens_cache_write: int | None
    output_tokens: int | None
    hidden_reasoning_tokens: int | None
    completeness: UsageCompleteness


def normalize_provider_usage(
    provider: str,
    raw_usage: dict[str, Any] | None,
    *,
    partial: bool = False,
) -> NormalizedUsage:
    """Convert raw provider usage into non-overlapping billing categories.

    Unknown or missing values are preserved as None rather than silently zeroed.
    """
    if not raw_usage:
        return NormalizedUsage(
            input_tokens_ordinary=None,
            input_tokens_cached_read=None,
            input_tokens_cache_write=None,
            output_tokens=None,
            hidden_reasoning_tokens=None,
            completeness=UsageCompleteness.UNKNOWN,
        )

    if provider == "openai":
        # OpenAI reports total prompt_tokens INCLUDING cached_tokens.
        # Subtract cached_tokens to avoid double counting.
        total_prompt = raw_usage.get("prompt_tokens")
        if total_prompt is None:
            total_prompt = raw_usage.get("input_tokens")

        prompt_details = raw_usage.get("prompt_tokens_details") or raw_usage.get("input_tokens_details") or {}
        cached_read = prompt_details.get("cached_tokens")

        if total_prompt is not None and cached_read is not None:
            ordinary = max(0, int(total_prompt) - int(cached_read))
            cached_read_int: int | None = int(cached_read)
        elif total_prompt is not None:
            ordinary = int(total_prompt)
            cached_read_int = 0
        else:
            ordinary = None
            cached_read_int = int(cached_read) if cached_read is not None else None

        output_tokens = raw_usage.get("completion_tokens")
        if output_tokens is None:
            output_tokens = raw_usage.get("output_tokens")
        output_int = int(output_tokens) if output_tokens is not None else None

        comp_details = raw_usage.get("completion_tokens_details") or raw_usage.get("output_tokens_details") or {}
        reasoning = comp_details.get("reasoning_tokens")
        reasoning_int = int(reasoning) if reasoning is not None else None

        cache_write_int: int | None = 0 if ordinary is not None else None

    elif provider == "anthropic":
        # Anthropic reports non-overlapping input_tokens, cache_read_input_tokens,
        # and cache_creation_input_tokens.
        raw_ord = raw_usage.get("input_tokens")
        raw_read = raw_usage.get("cache_read_input_tokens")
        raw_write = raw_usage.get("cache_creation_input_tokens")
        raw_out = raw_usage.get("output_tokens")

        ordinary = int(raw_ord) if raw_ord is not None else None
        cached_read_int = int(raw_read) if raw_read is not None else (0 if ordinary is not None else None)
        cache_write_int = int(raw_write) if raw_write is not None else (0 if ordinary is not None else None)
        output_int = int(raw_out) if raw_out is not None else None
        reasoning_int = None

    else:
        # Mock / generic already-normalized schema
        raw_ord = raw_usage.get("input_tokens_ordinary")
        raw_read = raw_usage.get("input_tokens_cached_read")
        raw_write = raw_usage.get("input_tokens_cache_write")
        raw_out = raw_usage.get("output_tokens")
        raw_reason = raw_usage.get("hidden_reasoning_tokens")

        ordinary = int(raw_ord) if raw_ord is not None else None
        cached_read_int = int(raw_read) if raw_read is not None else None
        cache_write_int = int(raw_write) if raw_write is not None else None
        output_int = int(raw_out) if raw_out is not None else None
        reasoning_int = int(raw_reason) if raw_reason is not None else None

    if partial:
        completeness = UsageCompleteness.INCOMPLETE
    elif ordinary is None or output_int is None:
        completeness = UsageCompleteness.INCOMPLETE
    else:
        completeness = UsageCompleteness.COMPLETE

    return NormalizedUsage(
        input_tokens_ordinary=ordinary,
        input_tokens_cached_read=cached_read_int,
        input_tokens_cache_write=cache_write_int,
        output_tokens=output_int,
        hidden_reasoning_tokens=reasoning_int,
        completeness=completeness,
    )


def compute_usage_cost(
    normalized: NormalizedUsage,
    pricing: ModelPricing | None,
) -> tuple[float | None, UsageCompleteness]:
    """Compute non-overlapping USD cost from normalized token counts and pricing."""
    if pricing is None:
        return None, UsageCompleteness.UNKNOWN

    if normalized.completeness == UsageCompleteness.UNKNOWN:
        return None, UsageCompleteness.UNKNOWN

    if normalized.input_tokens_ordinary is None or normalized.output_tokens is None:
        return None, UsageCompleteness.INCOMPLETE

    ordinary_cost = (normalized.input_tokens_ordinary / 1_000_000.0) * pricing.input_ordinary_per_1m
    cached_read_cost = ((normalized.input_tokens_cached_read or 0) / 1_000_000.0) * pricing.input_cached_read_per_1m
    cache_write_cost = ((normalized.input_tokens_cache_write or 0) / 1_000_000.0) * pricing.input_cache_write_per_1m
    output_cost = (normalized.output_tokens / 1_000_000.0) * pricing.output_per_1m

    reasoning_rate = (
        pricing.hidden_reasoning_per_1m
        if pricing.hidden_reasoning_per_1m is not None
        else pricing.output_per_1m
    )
    reasoning_cost = ((normalized.hidden_reasoning_tokens or 0) / 1_000_000.0) * reasoning_rate

    total = (
        ordinary_cost
        + cached_read_cost
        + cache_write_cost
        + output_cost
        + reasoning_cost
        + pricing.serving_overhead_per_request_usd
    )
    return round(total, 10), normalized.completeness


def compute_critical_path_ms(spans: list[SpanRecord]) -> float:
    """Compute wall-clock union duration across spans without double-counting overlap.

    Overlapping parallel operations (e.g., parallel retrieval calls) contribute
    only their merged interval length rather than the sum of individual durations.
    """
    if not spans:
        return 0.0
    intervals = sorted((min(s.start_ms, s.end_ms), max(s.start_ms, s.end_ms)) for s in spans)
    merged: list[tuple[float, float]] = [intervals[0]]
    for start, end in intervals[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return sum(end - start for start, end in merged)

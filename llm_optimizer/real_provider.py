"""Real provider configuration, thread-safe daily spend cap, and ledger-recording adapter wrapper."""

from __future__ import annotations

import json
import math
import os
import threading
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Any, Callable, Iterator, Mapping

from llm_optimizer.accounting import ModelPricing, PriceBook, compute_usage_cost, normalize_provider_usage
from llm_optimizer.adapters.anthropic_adapter import AnthropicAdapter
from llm_optimizer.adapters.base import (
    AdapterRequest,
    AdapterResponse,
    ProviderAdapter,
    ProviderError,
    StreamEvent,
)
from llm_optimizer.adapters.openai_adapter import OpenAIAdapter
from llm_optimizer.models import ProviderCapabilities

VALID_PROVIDERS = ("mock", "openai", "anthropic")


def utc_day_str() -> str:
    """Return the current UTC date as YYYY-MM-DD."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def _parse_positive_price(raw: str | None, env_name: str, model: str) -> float:
    text = (raw or "").strip()
    if not text:
        raise ValueError(f"{env_name} is required for unlisted model '{model}'.")
    try:
        val = float(text)
    except ValueError as exc:
        raise ValueError(f"{env_name} for model '{model}' must be a positive finite number.") from exc
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{env_name} for model '{model}' must be a positive finite number.")
    return val


@dataclass(frozen=True)
class ProviderConfig:
    """Runtime provider selection loaded from environment variables (API key redacted)."""

    provider: str = "mock"
    model: str = "gpt-4o"
    api_key: str | None = None
    base_url: str | None = None
    daily_spend_cap_usd: float | None = None
    custom_pricing: ModelPricing | None = None

    def build_price_book(self) -> PriceBook:
        """Build the shared PriceBook, registering custom_pricing when present."""
        book = PriceBook.default()
        if self.custom_pricing is not None:
            book.register(self.custom_pricing)
        return book

    def __post_init__(self) -> None:
        if self.provider != "mock":
            if self.custom_pricing is not None:
                for rate_name, rate_val in (
                    ("input_ordinary_per_1m", self.custom_pricing.input_ordinary_per_1m),
                    ("input_cached_read_per_1m", self.custom_pricing.input_cached_read_per_1m),
                    ("input_cache_write_per_1m", self.custom_pricing.input_cache_write_per_1m),
                    ("output_per_1m", self.custom_pricing.output_per_1m),
                ):
                    if not math.isfinite(rate_val) or rate_val <= 0.0:
                        raise ValueError(
                            f"Custom pricing {rate_name} for model '{self.model}' must be a positive finite number."
                        )
            if self.build_price_book().get("v1", self.provider, self.model) is None:
                raise ValueError(
                    f"Model '{self.model}' for provider '{self.provider}' has no entry in the default v1 price book; "
                    "refusing to start because the daily spend cap cannot be enforced."
                )

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> ProviderConfig:
        source = os.environ if env is None else env
        provider = (source.get("LLM_OPT_PROVIDER") or "mock").strip().lower()
        if provider not in VALID_PROVIDERS:
            raise ValueError(f"LLM_OPT_PROVIDER must be one of {VALID_PROVIDERS}, got '{provider}'.")

        if provider == "mock":
            model = (source.get("LLM_OPT_MODEL") or "gpt-4o").strip() or "gpt-4o"
            return cls(provider="mock", model=model, api_key=None, base_url=None, daily_spend_cap_usd=None)

        model = (source.get("LLM_OPT_MODEL") or "").strip()
        if not model:
            raise ValueError(f"LLM_OPT_MODEL is required when LLM_OPT_PROVIDER='{provider}'.")

        raw_cap = (source.get("LLM_OPT_DAILY_SPEND_CAP_USD") or "").strip()
        if not raw_cap:
            raise ValueError(
                f"LLM_OPT_DAILY_SPEND_CAP_USD is required when LLM_OPT_PROVIDER='{provider}'."
            )
        try:
            cap = float(raw_cap)
        except ValueError as exc:
            raise ValueError("LLM_OPT_DAILY_SPEND_CAP_USD must be a positive number.") from exc
        if not math.isfinite(cap) or cap <= 0.0:
            raise ValueError("LLM_OPT_DAILY_SPEND_CAP_USD must be a positive number.")

        key_env = "OPENAI_API_KEY" if provider == "openai" else "ANTHROPIC_API_KEY"
        api_key = (source.get(key_env) or "").strip()
        if not api_key:
            raise ValueError(f"{key_env} is required when LLM_OPT_PROVIDER='{provider}'.")

        custom_pricing: ModelPricing | None = None
        if PriceBook.default().get("v1", provider, model) is None:
            raw_in = (source.get("LLM_OPT_PRICE_INPUT_PER_1M") or "").strip()
            raw_out = (source.get("LLM_OPT_PRICE_OUTPUT_PER_1M") or "").strip()
            if not raw_in or not raw_out:
                raise ValueError(
                    f"Model '{model}' for provider '{provider}' has no entry in the default v1 price book; "
                    "set both LLM_OPT_PRICE_INPUT_PER_1M and LLM_OPT_PRICE_OUTPUT_PER_1M to register custom pricing."
                )
            in_rate = _parse_positive_price(raw_in, "LLM_OPT_PRICE_INPUT_PER_1M", model)
            out_rate = _parse_positive_price(raw_out, "LLM_OPT_PRICE_OUTPUT_PER_1M", model)
            raw_cached = (source.get("LLM_OPT_PRICE_CACHED_INPUT_PER_1M") or "").strip()
            cached_rate = (
                _parse_positive_price(raw_cached, "LLM_OPT_PRICE_CACHED_INPUT_PER_1M", model)
                if raw_cached
                else in_rate
            )
            custom_pricing = ModelPricing(
                provider=provider,
                model=model,
                price_version="v1",
                input_ordinary_per_1m=in_rate,
                input_cached_read_per_1m=cached_rate,
                input_cache_write_per_1m=in_rate,
                output_per_1m=out_rate,
            )

        base_url = (source.get("LLM_OPT_PROVIDER_BASE_URL") or "").strip() or None
        return cls(
            provider=provider,
            model=model,
            api_key=api_key,
            base_url=base_url,
            daily_spend_cap_usd=cap,
            custom_pricing=custom_pricing,
        )

    def __repr__(self) -> str:
        return (
            f"ProviderConfig(provider={self.provider!r}, model={self.model!r}, "
            f"api_key={'[SET]' if self.api_key else None}, "
            f"base_url={self.base_url!r}, daily_spend_cap_usd={self.daily_spend_cap_usd!r})"
        )


def compute_real_cost_usd(
    *,
    price_book: PriceBook,
    provider: str,
    model: str,
    raw_usage: dict[str, Any],
    price_version: str = "v1",
) -> float | None:
    """Compute non-overlapping USD cost using the shared accounting PriceBook, or None if unpriceable."""
    norm = normalize_provider_usage(provider, raw_usage, partial=False)
    pricing = price_book.get(price_version, provider, model)
    cost_usd, _ = compute_usage_cost(norm, pricing)
    return float(cost_usd) if cost_usd is not None else None


def estimate_max_call_cost_usd(
    *,
    price_book: PriceBook,
    provider: str,
    model: str,
    estimated_input_tokens: int,
    max_output_tokens: int,
    price_version: str = "v1",
) -> float:
    """Conservative upper-bound cost estimate for one in-flight call reservation."""
    pricing = price_book.get(price_version, provider, model)
    if pricing is None:
        raise ValueError(
            f"Model '{model}' for provider '{provider}' has no entry in the '{price_version}' price book."
        )
    in_cost = (max(1, estimated_input_tokens) / 1_000_000.0) * pricing.input_ordinary_per_1m
    out_cost = (max(1, max_output_tokens) / 1_000_000.0) * pricing.output_per_1m
    return round(in_cost + out_cost + pricing.serving_overhead_per_request_usd, 10)


class DailySpendTracker:
    """Thread-safe UTC daily spend tracker with in-flight reservations."""

    def __init__(
        self,
        *,
        daily_cap_usd: float,
        get_spent_today_fn: Callable[[str], float],
    ) -> None:
        if not math.isfinite(daily_cap_usd) or daily_cap_usd <= 0.0:
            raise ValueError("daily_cap_usd must be a positive number.")
        self._cap = float(daily_cap_usd)
        self._get_spent_today = get_spent_today_fn
        self._lock = threading.Lock()
        self._in_flight_by_day: dict[str, float] = {}

    def reserve(self, estimated_cost_usd: float) -> tuple[str, float]:
        """Atomically check today's spend + in-flight reservations and reserve estimated_cost_usd."""
        day = utc_day_str()
        est = max(0.0, float(estimated_cost_usd))
        with self._lock:
            spent = float(self._get_spent_today(day))
            in_flight = self._in_flight_by_day.get(day, 0.0)
            if spent + in_flight + est > self._cap:
                raise ProviderError(
                    "daily spend cap reached",
                    error_type="budget_exceeded",
                    retryable=False,
                )
            self._in_flight_by_day[day] = in_flight + est
        return day, est

    def release(self, day: str, reserved_usd: float) -> None:
        """Release a previously reserved in-flight amount."""
        with self._lock:
            rem = self._in_flight_by_day.get(day, 0.0) - max(0.0, float(reserved_usd))
            if rem <= 1e-12:
                self._in_flight_by_day.pop(day, None)
            else:
                self._in_flight_by_day[day] = rem


class LedgerRecordingProviderAdapter(ProviderAdapter):
    """Wraps a real ProviderAdapter with spend-cap enforcement and ledger recording."""

    def __init__(
        self,
        *,
        inner: ProviderAdapter,
        record_bill_fn: Callable[..., None],
        spend_tracker: DailySpendTracker,
        price_book: PriceBook | None = None,
        price_version: str = "v1",
    ) -> None:
        self._inner = inner
        self._record_bill_fn = record_bill_fn
        self._spend_tracker = spend_tracker
        self._price_book = price_book or PriceBook.default()
        self._price_version = price_version
        self._last_error_local = threading.local()

    @property
    def name(self) -> str:
        return self._inner.name

    @property
    def capabilities(self) -> ProviderCapabilities:
        return self._inner.capabilities

    def clear_last_error_type(self) -> None:
        self._last_error_local.error_type = None

    def get_last_error_type(self) -> str | None:
        return getattr(self._last_error_local, "error_type", None)

    def invoke(self, request: AdapterRequest, *, timeout_s: float) -> AdapterResponse:
        est_cost = estimate_max_call_cost_usd(
            price_book=self._price_book,
            provider=self.name,
            model=request.model,
            estimated_input_tokens=request.estimated_input_tokens,
            max_output_tokens=request.max_output_tokens,
            price_version=self._price_version,
        )
        try:
            day, reserved = self._spend_tracker.reserve(est_cost)
        except ProviderError as exc:
            self._last_error_local.error_type = exc.error_type
            raise

        try:
            response = self._inner.invoke(request, timeout_s=timeout_s)
            if not response.provider_request_id or not response.raw_usage:
                self._last_error_local.error_type = "bad_request"
                raise ProviderError(
                    "Provider response missing provider_request_id or raw_usage.",
                    error_type="bad_request",
                    retryable=False,
                )

            predicted_q: str | None = None
            try:
                predicted_q = json.loads(response.output_text).get("queue")
            except Exception:
                predicted_q = None

            real_cost = compute_real_cost_usd(
                price_book=self._price_book,
                provider=self.name,
                model=request.model,
                raw_usage=response.raw_usage,
                price_version=self._price_version,
            )
            recorded_cost = real_cost if real_cost is not None else est_cost
            self._record_bill_fn(
                provider_request_id=response.provider_request_id,
                provider=self.name,
                model=request.model,
                raw_usage=response.raw_usage,
                predicted_queue=predicted_q,
                simulated_duration_ms=response.simulated_total_ms,
                spend_day=day,
                spend_cost_usd=recorded_cost,
            )
            # Withhold inline usage so billing stays 'pending' until reconciliation
            return replace(response, raw_usage=None)
        except ProviderError as exc:
            self._last_error_local.error_type = exc.error_type
            raise
        finally:
            self._spend_tracker.release(day, reserved)

    def stream(self, request: AdapterRequest, *, timeout_s: float) -> Iterator[StreamEvent]:
        raise ProviderError(
            "Streaming is not supported on the review-app real provider path.",
            error_type="bad_request",
            retryable=False,
        )


def build_real_adapter(config: ProviderConfig) -> ProviderAdapter:
    """Instantiate the underlying OpenAI or Anthropic adapter from ProviderConfig."""
    if config.provider == "openai":
        kwargs: dict[str, Any] = {"api_key": config.api_key}
        if config.base_url:
            kwargs["base_url"] = config.base_url
        return OpenAIAdapter(**kwargs)
    if config.provider == "anthropic":
        kwargs = {"api_key": config.api_key}
        if config.base_url:
            kwargs["base_url"] = config.base_url
        return AnthropicAdapter(**kwargs)
    raise ValueError(f"Unsupported real provider: '{config.provider}'")

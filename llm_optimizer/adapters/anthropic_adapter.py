"""Zero-dependency Anthropic Messages HTTP adapter with prompt caching support."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any, Iterator

from llm_optimizer.adapters.base import (
    AdapterRequest,
    AdapterResponse,
    ProviderAdapter,
    ProviderError,
    StreamEvent,
)
from llm_optimizer.models import ProviderCapabilities


class AnthropicAdapter(ProviderAdapter):
    """Server-side Anthropic Messages HTTP adapter using Python stdlib."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str = "https://api.anthropic.com/v1",
        anthropic_version: str = "2023-06-01",
    ) -> None:
        self._api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        self._base_url = base_url.rstrip("/")
        self._anthropic_version = anthropic_version

    @property
    def name(self) -> str:
        return "anthropic"

    @property
    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            streaming=True,
            tool_calls=True,
            cached_token_reporting=True,
            prefix_cache_writes=True,
        )

    def _build_payload(self, request: AdapterRequest, *, stream: bool) -> dict[str, Any]:
        system_blocks: list[dict[str, Any]] = []
        messages: list[dict[str, Any]] = []

        for m in request.messages:
            if m.role == "system":
                block: dict[str, Any] = {"type": "text", "text": m.content}
                if request.native_prefix_cache and m.cache_control:
                    block["cache_control"] = {"type": m.cache_control}
                system_blocks.append(block)
            else:
                if request.native_prefix_cache and m.cache_control:
                    content: Any = [
                        {
                            "type": "text",
                            "text": m.content,
                            "cache_control": {"type": m.cache_control},
                        }
                    ]
                else:
                    content = m.content
                messages.append({"role": m.role, "content": content})

        payload: dict[str, Any] = {
            "model": request.model,
            "max_tokens": request.max_output_tokens,
            "messages": messages,
            "stream": stream,
        }
        if system_blocks:
            payload["system"] = system_blocks
        if request.tools:
            payload["tools"] = [
                {
                    "name": t.name,
                    "description": t.description,
                    "input_schema": t.parameters,
                }
                for t in request.tools
            ]
        for k, v in request.parameters.items():
            if k not in payload:
                payload[k] = v
        return payload

    def _make_request(self, payload: dict[str, Any]) -> urllib.request.Request:
        if not self._api_key:
            raise ProviderError(
                "ANTHROPIC_API_KEY is not configured on the server.",
                error_type="auth_error",
                retryable=False,
            )
        body = json.dumps(payload).encode("utf-8")
        return urllib.request.Request(
            url=f"{self._base_url}/messages",
            data=body,
            headers={
                "x-api-key": self._api_key,
                "anthropic-version": self._anthropic_version,
                "Content-Type": "application/json",
            },
            method="POST",
        )

    def _translate_http_error(self, exc: urllib.error.HTTPError) -> ProviderError:
        req_id = exc.headers.get("request-id") if exc.headers else None
        if exc.code == 429:
            return ProviderError("Anthropic rate limit (429)", error_type="rate_limit", retryable=True, provider_request_id=req_id)
        if exc.code >= 500:
            return ProviderError(f"Anthropic server error ({exc.code})", error_type="server_error", retryable=True, provider_request_id=req_id)
        return ProviderError(f"Anthropic client error ({exc.code})", error_type="bad_request", retryable=False, provider_request_id=req_id)

    def invoke(self, request: AdapterRequest, *, timeout_s: float) -> AdapterResponse:
        req = self._make_request(self._build_payload(request, stream=False))
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                req_id = resp.headers.get("request-id")
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise self._translate_http_error(exc) from exc
        except TimeoutError as exc:
            raise ProviderError("Anthropic request timed out", error_type="timeout", retryable=True) from exc
        except urllib.error.URLError as exc:
            raise ProviderError(f"Anthropic network error: {exc.reason}", error_type="disconnect", retryable=True) from exc

        text_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        for block in data.get("content") or []:
            if block.get("type") == "text":
                text_parts.append(block.get("text", ""))
            elif block.get("type") == "tool_use":
                tool_calls.append(block)

        usage = data.get("usage")
        return AdapterResponse(
            output_text="".join(text_parts),
            finish_reason=data.get("stop_reason") or "end_turn",
            raw_usage=usage,
            provider_request_id=req_id or data.get("id"),
            model_revision=data.get("model"),
            tool_calls=tuple(tool_calls),
            visible_output_tokens=(usage or {}).get("output_tokens"),
        )

    def stream(self, request: AdapterRequest, *, timeout_s: float) -> Iterator[StreamEvent]:
        req = self._make_request(self._build_payload(request, stream=True))
        try:
            resp = urllib.request.urlopen(req, timeout=timeout_s)
        except urllib.error.HTTPError as exc:
            raise self._translate_http_error(exc) from exc
        except TimeoutError as exc:
            raise ProviderError("Anthropic stream timed out", error_type="timeout", retryable=True) from exc
        except urllib.error.URLError as exc:
            raise ProviderError(f"Anthropic stream network error: {exc.reason}", error_type="disconnect", retryable=True) from exc

        with resp:
            req_id = resp.headers.get("request-id")
            yield StreamEvent(kind="header", provider_request_id=req_id)
            model_rev: str | None = None
            finish_reason: str | None = None
            usage_accum: dict[str, Any] = {}
            saw_message_stop = False

            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                event = json.loads(line[5:].strip())
                etype = event.get("type")
                if etype == "message_start":
                    msg = event.get("message") or {}
                    model_rev = msg.get("model") or model_rev
                    if msg.get("usage"):
                        usage_accum.update(msg["usage"])
                elif etype == "content_block_delta":
                    delta = event.get("delta") or {}
                    if delta.get("type") == "text_delta" and delta.get("text"):
                        yield StreamEvent(kind="visible_text", text=delta["text"])
                    elif delta.get("type") == "input_json_delta":
                        yield StreamEvent(kind="tool_event", tool_event=delta)
                    else:
                        yield StreamEvent(kind="empty_chunk")
                elif etype == "message_delta":
                    delta = event.get("delta") or {}
                    if delta.get("stop_reason"):
                        finish_reason = delta["stop_reason"]
                    if event.get("usage"):
                        usage_accum.update(event["usage"])
                elif etype == "message_stop":
                    saw_message_stop = True
                    break

            if not saw_message_stop:
                raise ProviderError(
                    "Anthropic stream ended prematurely before message_stop.",
                    error_type="disconnect",
                    retryable=True,
                    partial_usage=dict(usage_accum) if usage_accum else None,
                    provider_request_id=req_id,
                )

            if usage_accum:
                yield StreamEvent(
                    kind="usage",
                    raw_usage=usage_accum,
                    provider_request_id=req_id,
                    model_revision=model_rev,
                )
            yield StreamEvent(
                kind="done",
                finish_reason=finish_reason or "end_turn",
                provider_request_id=req_id,
                model_revision=model_rev,
            )

"""Zero-dependency OpenAI HTTP adapter with cached-token usage extraction."""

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


class OpenAIAdapter(ProviderAdapter):
    """Server-side OpenAI Chat Completions HTTP adapter using Python stdlib."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str = "https://api.openai.com/v1",
    ) -> None:
        self._api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self._base_url = base_url.rstrip("/")

    @property
    def name(self) -> str:
        return "openai"

    @property
    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            streaming=True,
            tool_calls=True,
            cached_token_reporting=True,
            prefix_cache_writes=False,
        )

    def _build_payload(self, request: AdapterRequest, *, stream: bool) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": request.model,
            "messages": [{"role": m.role, "content": m.content} for m in request.messages],
            "max_tokens": request.max_output_tokens,
            "stream": stream,
        }
        if stream:
            payload["stream_options"] = {"include_usage": True}
        if request.tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters,
                    },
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
                "OPENAI_API_KEY is not configured on the server.",
                error_type="auth_error",
                retryable=False,
            )
        body = json.dumps(payload).encode("utf-8")
        return urllib.request.Request(
            url=f"{self._base_url}/chat/completions",
            data=body,
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )

    def _translate_http_error(self, exc: urllib.error.HTTPError) -> ProviderError:
        req_id = exc.headers.get("x-request-id") if exc.headers else None
        if exc.code == 429:
            return ProviderError(f"OpenAI rate limit (429)", error_type="rate_limit", retryable=True, provider_request_id=req_id)
        if exc.code >= 500:
            return ProviderError(f"OpenAI server error ({exc.code})", error_type="server_error", retryable=True, provider_request_id=req_id)
        return ProviderError(f"OpenAI client error ({exc.code})", error_type="bad_request", retryable=False, provider_request_id=req_id)

    def invoke(self, request: AdapterRequest, *, timeout_s: float) -> AdapterResponse:
        req = self._make_request(self._build_payload(request, stream=False))
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                req_id = resp.headers.get("x-request-id")
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise self._translate_http_error(exc) from exc
        except TimeoutError as exc:
            raise ProviderError("OpenAI request timed out", error_type="timeout", retryable=True) from exc
        except urllib.error.URLError as exc:
            raise ProviderError(f"OpenAI network error: {exc.reason}", error_type="disconnect", retryable=True) from exc

        choice = (data.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        content = message.get("content") or ""
        tool_calls = tuple(message.get("tool_calls") or ())
        usage = data.get("usage")
        comp_details = (usage or {}).get("completion_tokens_details") or {}

        return AdapterResponse(
            output_text=content,
            finish_reason=choice.get("finish_reason") or "stop",
            raw_usage=usage,
            provider_request_id=req_id or data.get("id"),
            model_revision=data.get("model"),
            tool_calls=tool_calls,
            visible_output_tokens=(usage or {}).get("completion_tokens"),
            hidden_reasoning_tokens=comp_details.get("reasoning_tokens"),
        )

    def stream(self, request: AdapterRequest, *, timeout_s: float) -> Iterator[StreamEvent]:
        req = self._make_request(self._build_payload(request, stream=True))
        try:
            resp = urllib.request.urlopen(req, timeout=timeout_s)
        except urllib.error.HTTPError as exc:
            raise self._translate_http_error(exc) from exc
        except TimeoutError as exc:
            raise ProviderError("OpenAI stream timed out", error_type="timeout", retryable=True) from exc
        except urllib.error.URLError as exc:
            raise ProviderError(f"OpenAI stream network error: {exc.reason}", error_type="disconnect", retryable=True) from exc

        with resp:
            req_id = resp.headers.get("x-request-id")
            yield StreamEvent(kind="header", provider_request_id=req_id)
            finish_reason: str | None = None
            model_rev: str | None = None
            saw_done_marker = False
            last_usage: dict[str, Any] | None = None
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                payload_str = line[5:].strip()
                if payload_str == "[DONE]":
                    saw_done_marker = True
                    break
                chunk = json.loads(payload_str)
                model_rev = chunk.get("model") or model_rev
                if chunk.get("usage"):
                    last_usage = chunk["usage"]
                    yield StreamEvent(
                        kind="usage",
                        raw_usage=chunk["usage"],
                        provider_request_id=req_id or chunk.get("id"),
                        model_revision=model_rev,
                    )
                choices = chunk.get("choices") or []
                if not choices:
                    yield StreamEvent(kind="empty_chunk")
                    continue
                delta = choices[0].get("delta") or {}
                if choices[0].get("finish_reason"):
                    finish_reason = choices[0]["finish_reason"]
                if delta.get("tool_calls"):
                    yield StreamEvent(kind="tool_event", tool_event={"tool_calls": delta["tool_calls"]})
                text = delta.get("content")
                if text:
                    yield StreamEvent(kind="visible_text", text=text)
                else:
                    yield StreamEvent(kind="empty_chunk")

            if not saw_done_marker and finish_reason is None:
                raise ProviderError(
                    "OpenAI stream ended prematurely before completion marker.",
                    error_type="disconnect",
                    retryable=True,
                    partial_usage=last_usage,
                    provider_request_id=req_id,
                )

            yield StreamEvent(
                kind="done",
                finish_reason=finish_reason or "stop",
                provider_request_id=req_id,
                model_revision=model_rev,
            )

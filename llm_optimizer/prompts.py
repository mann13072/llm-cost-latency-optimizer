"""Versioned prompt and context builder with stable-prefix support."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Callable

from llm_optimizer.models import Message, ToolDefinition


@dataclass(frozen=True)
class BuiltPrompt:
    """Rendered provider-neutral prompt plus privacy-safe hashes."""

    prompt_version: str
    tool_version: str
    messages: tuple[Message, ...]
    tools: tuple[ToolDefinition, ...]
    prefix_hash: str
    effective_input_hash: str
    estimated_input_tokens: int
    estimated_prefix_tokens: int


@dataclass(frozen=True)
class PromptTemplate:
    """Versioned template that turns feature input into messages and tools.

    Keeping static instructions and tool schemas in the prefix allows native
    provider prefix caching when enabled by the policy.
    """

    prompt_version: str
    render_fn: Callable[[dict[str, Any], bool], tuple[list[Message], list[ToolDefinition]]]
    tool_version: str = "none"
    stable_prefix: bool = True


def _estimate_tokens(text: str) -> int:
    # Fast deterministic approximation (~4 chars/token) used only for local pre-flight diagnostics
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


class PromptBuilder:
    """Registry and renderer for versioned feature prompt templates."""

    def __init__(self) -> None:
        self._templates: dict[str, PromptTemplate] = {}

    def register(self, template: PromptTemplate) -> None:
        self._templates[template.prompt_version] = template

    def build(
        self,
        prompt_version: str,
        feature_input: dict[str, Any],
        *,
        native_prefix_cache: bool = False,
    ) -> BuiltPrompt:
        template = self._templates.get(prompt_version)
        if template is None:
            raise KeyError(f"Prompt template not registered: '{prompt_version}'")

        raw_messages, raw_tools = template.render_fn(feature_input, native_prefix_cache)
        messages = tuple(raw_messages)
        tools = tuple(raw_tools)

        # Compute privacy-safe hashes of the stable prefix and full effective input
        prefix_parts = [
            {"role": m.role, "content": m.content, "cache_control": m.cache_control}
            for m in messages
            if m.cache_control is not None or m.role == "system"
        ]
        if tools:
            prefix_parts.append(
                {
                    "tools": [
                        {"name": t.name, "description": t.description, "parameters": t.parameters}
                        for t in tools
                    ]
                }
            )
        prefix_blob = json.dumps(prefix_parts, sort_keys=True, ensure_ascii=True)
        prefix_hash = hashlib.sha256(prefix_blob.encode("utf-8")).hexdigest()[:16]

        full_blob = json.dumps(
            {
                "messages": [{"role": m.role, "content": m.content} for m in messages],
                "tools": [
                    {"name": t.name, "description": t.description, "parameters": t.parameters}
                    for t in tools
                ],
            },
            sort_keys=True,
            ensure_ascii=True,
        )
        effective_input_hash = hashlib.sha256(full_blob.encode("utf-8")).hexdigest()

        total_tokens = sum(_estimate_tokens(m.content) for m in messages) + sum(
            _estimate_tokens(json.dumps(t.parameters, sort_keys=True) + t.description) for t in tools
        )
        prefix_tokens = sum(
            _estimate_tokens(m.content) for m in messages if m.cache_control is not None or m.role == "system"
        ) + sum(_estimate_tokens(json.dumps(t.parameters, sort_keys=True) + t.description) for t in tools)

        return BuiltPrompt(
            prompt_version=prompt_version,
            tool_version=template.tool_version,
            messages=messages,
            tools=tools,
            prefix_hash=prefix_hash,
            effective_input_hash=effective_input_hash,
            estimated_input_tokens=total_tokens,
            estimated_prefix_tokens=prefix_tokens,
        )

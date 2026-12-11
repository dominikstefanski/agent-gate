"""Agent adapter for the Claude Messages API (``anthropic`` SDK).

Translation choices:

* Assistant turns this adapter produced are replayed with their original content blocks
  (``AssistantMessage.raw``), including thinking blocks. Current Claude models check that
  replayed thinking is unchanged, and rebuilding the turn from text + tool calls would
  drop it.
* All tool results from one step go back in a single user message, which is what the API
  expects for parallel tool calls.
* Thinking is left at the model default (adaptive on current models) and depth is set
  with ``output_config.effort``; ``temperature`` and thinking budgets are rejected by
  current models, so they are not sent.
* Refusal fallbacks (``fallbacks: "default"``) are on by default, except for Haiku models,
  which have no server-side fallback. A request that is still refused raises
  :class:`AgentError`, which the runner records as a failed trial.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from agent_gate.agents.base import AgentError
from agent_gate.types import (
    AssistantMessage,
    Message,
    ToolCall,
    ToolResultsMessage,
    ToolSpec,
    UserMessage,
)

PROVIDER = "anthropic"
FALLBACK_BETA = "server-side-fallback-2026-07-01"
# Stop reasons after which the turn is incomplete and must not be graded as a reply.
TRUNCATED = ("max_tokens", "model_context_window_exceeded")


def supports_fallbacks(model: str) -> bool:
    """Server-side refusal fallbacks exist for Opus, Sonnet and Fable, not for Haiku."""
    return not model.startswith("claude-haiku")


def to_anthropic_tools(tools: Sequence[ToolSpec]) -> list[dict[str, Any]]:
    return [
        {"name": t.name, "description": t.description, "input_schema": t.input_schema}
        for t in tools
    ]


def _assistant_content(m: AssistantMessage) -> list[Any]:
    if m.raw_provider == PROVIDER and m.raw is not None:
        return list(m.raw)
    blocks: list[Any] = []
    if m.text:
        blocks.append({"type": "text", "text": m.text})
    blocks.extend(
        {"type": "tool_use", "id": c.id, "name": c.name, "input": c.args} for c in m.tool_calls
    )
    return blocks


def to_anthropic_messages(messages: Sequence[Message]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []

    def add_user_blocks(blocks: list[dict[str, Any]]) -> None:
        # Merge into a preceding user message (e.g. a scripted user turn that follows tool
        # results when the step limit cut a turn short) so roles keep alternating.
        if out and out[-1]["role"] == "user":
            out[-1]["content"].extend(blocks)
        else:
            out.append({"role": "user", "content": blocks})

    for m in messages:
        if isinstance(m, UserMessage):
            add_user_blocks([{"type": "text", "text": m.content}])
        elif isinstance(m, ToolResultsMessage):
            add_user_blocks(
                [
                    {
                        "type": "tool_result",
                        "tool_use_id": r.call_id,
                        "content": json.dumps(r.output),
                        "is_error": r.is_error,
                    }
                    for r in m.results
                ]
            )
        else:
            content = _assistant_content(m)
            if content:  # an empty assistant turn cannot be sent back; skip it
                out.append({"role": "assistant", "content": content})
    return out


class AnthropicAgent:
    def __init__(
        self,
        model: str = "claude-opus-5-5",
        *,
        system: str,
        client: Any = None,
        max_tokens: int = 16000,
        effort: str | None = "medium",
        use_fallbacks: bool | None = None,  # None: on where the model supports them
    ) -> None:
        self.model = model
        self.label = f"anthropic:{model}"
        self.system = system
        self.max_tokens = max_tokens
        self.effort = effort
        self.use_fallbacks = supports_fallbacks(model) if use_fallbacks is None else use_fallbacks
        if client is None:
            import anthropic

            client = anthropic.Anthropic()  # credentials from the environment
        self.client = client

    def respond(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> AssistantMessage:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": self.system,
            "messages": to_anthropic_messages(messages),
            "tools": to_anthropic_tools(tools),
        }
        if self.effort:
            kwargs["output_config"] = {"effort": self.effort}
        if self.use_fallbacks:
            response = self.client.beta.messages.create(
                **kwargs, betas=[FALLBACK_BETA], fallbacks="default"
            )
        else:
            response = self.client.messages.create(**kwargs)

        if response.stop_reason == "refusal":
            details = getattr(response, "stop_details", None)
            raise AgentError(f"model refused (category {getattr(details, 'category', None)})")
        if response.stop_reason in TRUNCATED:
            raise AgentError(f"response truncated ({response.stop_reason})")

        text_parts: list[str] = []
        calls: list[ToolCall] = []
        for block in response.content:
            kind = getattr(block, "type", None)
            if kind == "text":
                text_parts.append(block.text)
            elif kind == "tool_use":
                calls.append(ToolCall(id=block.id, name=block.name, args=dict(block.input)))
        return AssistantMessage(
            text="".join(text_parts).strip(),
            tool_calls=calls,
            raw=list(response.content),
            raw_provider=PROVIDER,
        )

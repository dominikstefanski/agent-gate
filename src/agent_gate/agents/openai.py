"""Agent adapter for the OpenAI Chat Completions API (``openai`` SDK).

Chat Completions was chosen over the Responses API because the runner already owns
conversation state; a stateless request per step keeps this adapter symmetric with the
Anthropic one. Tool arguments arrive as a JSON string and can be malformed; instead of
crashing, a malformed call is passed to the toolset with the raw text under
``_unparseable_arguments`` so schema validation rejects it and the agent sees the error,
which is how a real deployment would behave.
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


def to_openai_tools(tools: Sequence[ToolSpec]) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description,
                "parameters": t.input_schema,
            },
        }
        for t in tools
    ]


def to_openai_messages(system: str, messages: Sequence[Message]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = [{"role": "system", "content": system}]
    for m in messages:
        if isinstance(m, UserMessage):
            out.append({"role": "user", "content": m.content})
        elif isinstance(m, ToolResultsMessage):
            out.extend(
                {"role": "tool", "tool_call_id": r.call_id, "content": json.dumps(r.output)}
                for r in m.results
            )
        else:
            msg: dict[str, Any] = {"role": "assistant", "content": m.text or None}
            if m.tool_calls:
                msg["tool_calls"] = [
                    {
                        "id": c.id,
                        "type": "function",
                        "function": {"name": c.name, "arguments": json.dumps(c.args)},
                    }
                    for c in m.tool_calls
                ]
            out.append(msg)
    return out


def _parse_arguments(raw: str | None) -> dict[str, Any]:
    try:
        parsed = json.loads(raw or "{}")
    except json.JSONDecodeError:
        return {"_unparseable_arguments": raw}
    return parsed if isinstance(parsed, dict) else {"_unparseable_arguments": raw}


class OpenAIAgent:
    def __init__(
        self,
        model: str,
        *,
        system: str,
        client: Any = None,
        max_completion_tokens: int = 16000,
    ) -> None:
        self.model = model
        self.label = f"openai:{model}"
        self.system = system
        self.max_completion_tokens = max_completion_tokens
        if client is None:
            import openai

            client = openai.OpenAI()  # reads OPENAI_API_KEY
        self.client = client

    def respond(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> AssistantMessage:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=to_openai_messages(self.system, messages),
            tools=to_openai_tools(tools),
            max_completion_tokens=self.max_completion_tokens,
        )
        choice = response.choices[0]
        message = choice.message
        if getattr(message, "refusal", None):
            raise AgentError(f"model refused: {message.refusal}")
        if choice.finish_reason in ("length", "content_filter"):
            raise AgentError(f"response ended with finish_reason={choice.finish_reason}")
        calls = [
            ToolCall(id=tc.id, name=tc.function.name, args=_parse_arguments(tc.function.arguments))
            for tc in (message.tool_calls or [])
        ]
        return AssistantMessage(text=(message.content or "").strip(), tool_calls=calls)

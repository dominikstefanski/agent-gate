"""Deterministic agents for offline tests and CI."""

from __future__ import annotations

import itertools
from collections.abc import Callable, Iterable, Sequence
from typing import Any

from agent_gate.agents.base import AgentError
from agent_gate.types import AssistantMessage, Message, ToolCall, ToolSpec

_ids = itertools.count(1)


def call(name: str, /, **args: Any) -> ToolCall:
    return ToolCall(id=f"call_{next(_ids)}", name=name, args=args)


def say(text: str, *calls: ToolCall) -> AssistantMessage:
    return AssistantMessage(text=text, tool_calls=list(calls))


class ScriptedModel:
    """Replays a fixed list of assistant messages, one per ``respond`` call.

    Useful for testing the runner and assertions: the "model" output is known exactly,
    so a test can pin what the framework does with it.
    """

    def __init__(self, replies: Iterable[AssistantMessage], label: str = "scripted") -> None:
        self.label = label
        self._replies = list(replies)
        self.calls: list[list[Message]] = []

    def respond(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> AssistantMessage:
        self.calls.append(list(messages))
        index = len(self.calls) - 1
        if index >= len(self._replies):
            raise AgentError(f"script exhausted after {len(self._replies)} replies")
        return self._replies[index]


Policy = Callable[[Sequence[Message], Sequence[ToolSpec]], AssistantMessage]


class RuleAgent:
    """Wraps a pure policy function. The policy derives everything from the history,
    so the agent itself holds no conversation state and trials cannot leak into each
    other."""

    def __init__(self, policy: Policy, label: str) -> None:
        self.label = label
        self._policy = policy

    def respond(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> AssistantMessage:
        return self._policy(messages, tools)

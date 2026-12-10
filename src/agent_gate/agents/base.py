"""The Agent protocol.

An agent is one function: the conversation so far plus the available tool schemas in,
one assistant message (text and/or tool calls) out. The runner owns the tool loop: it
executes the calls against the mock toolset and calls the agent again until it answers
without tool calls. Keeping the loop out of the adapters means every provider is
exercised by the same loop, so fault injection, step limits and transcript capture
behave identically whichever model is under test.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from agent_gate.types import AssistantMessage, Message, ToolSpec


@runtime_checkable
class Agent(Protocol):
    label: str

    def respond(
        self, messages: Sequence[Message], tools: Sequence[ToolSpec]
    ) -> AssistantMessage: ...


class AgentError(Exception):
    """The agent could not produce a usable turn (refusal, truncation, provider error)."""

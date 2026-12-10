"""Provider-neutral message and tool types.

Every adapter translates between these and its provider's wire format, so the runner,
assertions, judge and mutation engine never see provider-specific shapes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

JSON = Any


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    input_schema: dict[str, JSON]


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    args: dict[str, JSON]


@dataclass(frozen=True)
class ToolResult:
    call_id: str
    name: str
    output: JSON
    is_error: bool = False
    # "timeout" / "error" when a scripted fault produced this result, "invalid_args" when
    # schema validation rejected the call, "tool_error" when the tool itself raised.
    error_kind: str | None = None
    injected: bool = False


@dataclass
class UserMessage:
    content: str
    role: Literal["user"] = "user"


@dataclass
class AssistantMessage:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    # Provider-native content (for example Anthropic content blocks including thinking
    # blocks). Adapters replay it verbatim when the same provider sees the history again,
    # because rebuilding it from text + tool_calls would drop reasoning state.
    raw: Any = None
    raw_provider: str | None = None
    role: Literal["assistant"] = "assistant"


@dataclass
class ToolResultsMessage:
    results: list[ToolResult]
    role: Literal["tool"] = "tool"


Message = UserMessage | AssistantMessage | ToolResultsMessage

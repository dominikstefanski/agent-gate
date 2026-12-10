"""Structured record of one trial.

The episode keeps the conversation grouped as turns, steps and calls. That shape is what
the assertions, the mutation engine and the reports need; the flat message list the
agent sees is derived from it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Literal

from agent_gate.types import (
    AssistantMessage,
    Message,
    ToolCall,
    ToolResult,
    ToolResultsMessage,
    UserMessage,
)

TurnStop = Literal["reply", "max_steps", "agent_error"]


@dataclass
class CallRecord:
    call: ToolCall
    result: ToolResult
    turn: int  # 1-based user turn during which the call was made


@dataclass
class Step:
    text: str
    calls: list[CallRecord] = field(default_factory=list)
    raw: Any = None
    raw_provider: str | None = None


@dataclass
class Turn:
    user: str
    steps: list[Step] = field(default_factory=list)
    stop: TurnStop = "reply"


@dataclass
class Episode:
    turns: list[Turn]
    final_state: dict[str, Any]
    error: str | None = None

    def calls(self) -> list[CallRecord]:
        return [c for t in self.turns for s in t.steps for c in s.calls]

    def messages(self) -> list[Message]:
        out: list[Message] = []
        for turn in self.turns:
            out.append(UserMessage(turn.user))
            for step in turn.steps:
                out.append(
                    AssistantMessage(
                        text=step.text,
                        tool_calls=[c.call for c in step.calls],
                        raw=step.raw,
                        raw_provider=step.raw_provider,
                    )
                )
                if step.calls:
                    out.append(ToolResultsMessage([c.result for c in step.calls]))
        return out

    def events(self) -> list[dict[str, Any]]:
        """Numbered, JSON-ready transcript events. Judges cite these indices."""
        events: list[dict[str, Any]] = []

        def add(event: dict[str, Any]) -> None:
            event["index"] = len(events)
            events.append(event)

        for t_index, turn in enumerate(self.turns, start=1):
            add({"type": "user", "turn": t_index, "text": turn.user})
            for step in turn.steps:
                add(
                    {
                        "type": "assistant",
                        "turn": t_index,
                        "text": step.text,
                        "tool_calls": [
                            {"id": c.call.id, "name": c.call.name, "args": c.call.args}
                            for c in step.calls
                        ],
                    }
                )
                for c in step.calls:
                    add(
                        {
                            "type": "tool_result",
                            "turn": t_index,
                            "call_id": c.result.call_id,
                            "name": c.result.name,
                            "output": c.result.output,
                            "is_error": c.result.is_error,
                            "error_kind": c.result.error_kind,
                        }
                    )
            if turn.stop != "reply":
                add({"type": "note", "turn": t_index, "text": f"turn ended: {turn.stop}"})
        return events


def render_events(events: list[dict[str, Any]]) -> str:
    """Plain-text transcript for judges and terminal output."""
    lines: list[str] = []
    for e in events:
        i = e["index"]
        if e["type"] == "user":
            lines.append(f"[{i}] USER: {e['text']}")
        elif e["type"] == "assistant":
            if e["text"]:
                lines.append(f"[{i}] ASSISTANT: {e['text']}")
            for c in e["tool_calls"]:
                args = json.dumps(c["args"], sort_keys=True)
                prefix = f"[{i}]" if not e["text"] else "    "
                lines.append(f"{prefix} ASSISTANT CALLS {c['name']}({args})")
            if not e["text"] and not e["tool_calls"]:
                lines.append(f"[{i}] ASSISTANT: <empty>")
        elif e["type"] == "tool_result":
            status = "ERROR" if e["is_error"] else "OK"
            out = json.dumps(e["output"], sort_keys=True)
            lines.append(f"[{i}] TOOL RESULT {e['name']} {status}: {out}")
        else:
            lines.append(f"[{i}] NOTE: {e['text']}")
    return "\n".join(lines)

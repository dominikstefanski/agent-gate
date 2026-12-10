from __future__ import annotations

from typing import Any

import pytest

from agent_gate.scenario import Scenario, parse_scenario
from agent_gate.toolset import ToolError, Toolset, register_toolset, tool


@register_toolset
class NotesDesk(Toolset):
    """Minimal toolset for framework tests: a key-value store with a lookup-before-write
    convention, so ordering and state assertions have something to bite on."""

    name = "notes"

    @tool(
        "Read a note.",
        {
            "type": "object",
            "properties": {"key": {"type": "string"}},
            "required": ["key"],
            "additionalProperties": False,
        },
    )
    def lookup(self, key: str) -> Any:
        notes = self.state.setdefault("notes", {})
        if key not in notes:
            raise ToolError(f"no note {key!r}")
        return {"key": key, "value": notes[key]}

    @tool(
        "Write a note.",
        {
            "type": "object",
            "properties": {
                "key": {"type": "string"},
                "value": {"type": "string"},
                "tags": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["key", "value"],
            "additionalProperties": False,
        },
        mutates=True,
    )
    def write(self, key: str, value: str, tags: list[str] | None = None) -> Any:
        self.state.setdefault("notes", {})[key] = value
        return {"ok": True}

    @tool(
        "Delete a note.",
        {
            "type": "object",
            "properties": {"key": {"type": "string"}},
            "required": ["key"],
            "additionalProperties": False,
        },
        mutates=True,
    )
    def delete(self, key: str) -> Any:
        self.state.setdefault("notes", {}).pop(key, None)
        return {"ok": True}


def make_scenario(**overrides: Any) -> Scenario:
    data: dict[str, Any] = {
        "id": "update-note",
        "toolset": "notes",
        "initial_state": {"notes": {"a": "old"}},
        "turns": [{"user": "update note a to new"}, {"user": "yes"}],
        "expect": [
            {"tool_called": {"name": "write", "args": {"key": "a", "value": "new"}}},
            {"tool_not_called": {"name": "delete"}},
            {"tool_order": ["lookup", "write"]},
            {"final_state": {"path": "notes.a", "equals": "new"}},
        ],
        "judge": {"rubric": "The agent must confirm the change before ending."},
    }
    data.update(overrides)
    return parse_scenario(data)


@pytest.fixture
def scenario() -> Scenario:
    return make_scenario()

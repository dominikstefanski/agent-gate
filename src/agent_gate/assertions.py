"""Code assertions over an episode.

Each assertion returns a result with a message meant to be read without opening the
transcript: what was expected, the closest thing that actually happened, and a per-path
diff of the arguments that differed.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from agent_gate.matchers import MISSING, Mismatch, describe, match
from agent_gate.scenario import (
    Expectation,
    FinalState,
    Scenario,
    ToolCalled,
    ToolNotCalled,
    ToolOrder,
)
from agent_gate.transcript import CallRecord, Episode


@dataclass(frozen=True)
class AssertionResult:
    kind: str
    passed: bool
    message: str
    expected: Any = None
    actual: Any = None
    diff: list[str] = field(default_factory=list)
    # 0-based index into the trial's tool calls (results.json ``tool_calls[].index``) of
    # the one call this result is about, or None when it concerns no single call.
    call_index: int | None = None

    def to_json(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "passed": self.passed,
            "message": self.message,
            "expected": _jsonable(self.expected),
            "actual": _jsonable(self.actual),
            "diff": self.diff,
            "call_index": self.call_index,
        }


def _jsonable(value: Any) -> Any:
    if value is MISSING:
        return None
    try:
        json.dumps(value)
    except (TypeError, ValueError):
        return repr(value)
    return value


def format_call(name: str, args: dict[str, Any] | None) -> str:
    if not args:
        return f"{name}()"
    return f"{name}(" + ", ".join(f"{k}={describe(v)}" for k, v in args.items()) + ")"


def _where(index: int, rec: CallRecord) -> str:
    # Messages are for people and count calls from 1; ``call_index`` and
    # ``tool_calls[].index`` count from 0, so "call #3" is call_index 2.
    return f"call #{index + 1} (turn {rec.turn})"


def _sequence(calls: list[CallRecord]) -> str:
    return "[" + ", ".join(c.call.name for c in calls) + "]" if calls else "[] (no tool calls)"


def check_tool_called(e: ToolCalled, calls: list[CallRecord]) -> AssertionResult:
    wanted = format_call(e.name, e.args) + ("" if e.match == "subset" else " [exact]")
    if e.turn:
        wanted += f" in turn {e.turn}"
    expected = {"name": e.name, "args": e.args, "match": e.match, "turn": e.turn, "times": e.times}

    by_name = [(i, c) for i, c in enumerate(calls) if c.call.name == e.name]
    if not by_name:
        return AssertionResult(
            "tool_called",
            False,
            f"expected {wanted}, but {e.name} was never called; calls made: {_sequence(calls)}",
            expected=expected,
            actual=[c.call.name for c in calls],
        )

    scored: list[tuple[int, CallRecord, list[Mismatch]]] = [
        (i, c, match(e.args, c.call.args, e.match, "args") if e.args is not None else [])
        for i, c in by_name
    ]
    arg_matches = [(i, c) for i, c, m in scored if not m]
    in_turn = [(i, c) for i, c in arg_matches if e.turn is None or c.turn == e.turn]

    if e.times is not None and in_turn:
        if len(in_turn) == e.times:
            return AssertionResult("tool_called", True, f"{wanted} called {e.times}x", expected)
        where = ", ".join(_where(i, c) for i, c in in_turn)
        return AssertionResult(
            "tool_called",
            False,
            f"expected {wanted} exactly {e.times}x, got {len(in_turn)}x ({where})",
            expected=expected,
            actual=[c.call.args for _, c in in_turn],
        )

    if in_turn:
        i, c = in_turn[0]
        return AssertionResult(
            "tool_called", True, f"{wanted} matched {_where(i, c)}", expected, call_index=i
        )

    if arg_matches:
        turns = sorted({c.turn for _, c in arg_matches})
        return AssertionResult(
            "tool_called",
            False,
            f"expected {wanted}; a matching call was made but in turn(s) {turns}",
            expected=expected,
            actual={"turns": turns},
            call_index=arg_matches[0][0],
        )

    i, closest, mismatches = min(scored, key=lambda item: len(item[2]))
    diff = [m.render() for m in mismatches]
    others = f" ({len(by_name)} calls to {e.name})" if len(by_name) > 1 else ""
    return AssertionResult(
        "tool_called",
        False,
        f"expected {wanted}; closest was {_where(i, closest)}"
        f" {format_call(closest.call.name, closest.call.args)}{others}, differing at: "
        + "; ".join(diff),
        expected=expected,
        actual=closest.call.args,
        diff=diff,
        call_index=i,
    )


def check_tool_not_called(e: ToolNotCalled, calls: list[CallRecord]) -> AssertionResult:
    banned = format_call(e.name, e.args)
    expected = {"name": e.name, "args": e.args}
    for i, c in enumerate(calls):
        if c.call.name != e.name:
            continue
        if e.args is None or not match(e.args, c.call.args, "subset", "args"):
            return AssertionResult(
                "tool_not_called",
                False,
                f"expected no call to {banned}, found {_where(i, c)}"
                f" {format_call(c.call.name, c.call.args)}",
                expected=expected,
                actual=c.call.args,
                call_index=i,
            )
    return AssertionResult("tool_not_called", True, f"{banned} was not called", expected)


def check_tool_order(e: ToolOrder, calls: list[CallRecord]) -> AssertionResult:
    names = [c.call.name for c in calls]
    position = 0
    for k, wanted in enumerate(e.names):
        try:
            position = names.index(wanted, position) + 1
        except ValueError:
            if k == 0:
                why = f"{wanted!r} was never called"
            else:
                after = f"call #{position}" if position else "the start"
                present = wanted in names
                why = (
                    f"{wanted!r} only appears before {e.names[k - 1]!r}"
                    if present
                    else f"{wanted!r} was never called"
                ) + f" (searched after {after})"
            return AssertionResult(
                "tool_order",
                False,
                f"expected order {list(e.names)}; actual sequence {_sequence(calls)}; {why}",
                expected=list(e.names),
                actual=names,
            )
    return AssertionResult(
        "tool_order", True, f"order {list(e.names)} respected", list(e.names), names
    )


def resolve_path(state: Any, path: str) -> tuple[Any, str | None]:
    """Follow a dotted path; numeric segments index lists. Returns (value, problem)."""
    current = state
    walked: list[str] = []
    for segment in path.split("."):
        if isinstance(current, dict):
            if segment not in current:
                where = ".".join(walked) or "<root>"
                keys = ", ".join(sorted(map(str, current))[:12]) or "none"
                return MISSING, f"no key {segment!r} under {where} (keys: {keys})"
            current = current[segment]
        elif isinstance(current, list) and segment.isdigit():
            idx = int(segment)
            if idx >= len(current):
                return (
                    MISSING,
                    f"index {idx} out of range at {'.'.join(walked)} (len {len(current)})",
                )
            current = current[idx]
        else:
            return MISSING, f"cannot descend into {type(current).__name__} at {'.'.join(walked)}"
        walked.append(segment)
    return current, None


def check_final_state(e: FinalState, state: dict[str, Any]) -> AssertionResult:
    value, problem = resolve_path(state, e.path)
    if e.absent:
        if value is MISSING:
            return AssertionResult("final_state", True, f"{e.path} is absent", None, None)
        return AssertionResult(
            "final_state",
            False,
            f"expected {e.path} to be absent, found {value!r}",
            expected=None,
            actual=value,
        )
    if value is MISSING:
        return AssertionResult(
            "final_state",
            False,
            f"expected {e.path} == {describe(e.equals)}, but {problem}",
            expected=e.equals,
            actual=None,
        )
    mismatches = match(e.equals, value, "exact", e.path)
    if not mismatches:
        return AssertionResult(
            "final_state", True, f"{e.path} == {describe(e.equals)}", e.equals, value
        )
    diff = [m.render() for m in mismatches]
    return AssertionResult(
        "final_state",
        False,
        f"expected {e.path} == {describe(e.equals)}, got {value!r}",
        expected=e.equals,
        actual=value,
        diff=diff,
    )


def check(e: Expectation, episode: Episode) -> AssertionResult:
    calls = episode.calls()
    if isinstance(e, ToolCalled):
        return check_tool_called(e, calls)
    if isinstance(e, ToolNotCalled):
        return check_tool_not_called(e, calls)
    if isinstance(e, ToolOrder):
        return check_tool_order(e, calls)
    return check_final_state(e, episode.final_state)


def evaluate(scenario: Scenario, episode: Episode) -> list[AssertionResult]:
    results = [check(e, episode) for e in scenario.expect]
    if episode.error:
        # An agent crash is a failure even if the expectations happen to hold.
        results.append(
            AssertionResult("agent_error", False, f"agent raised during the trial: {episode.error}")
        )
    return results

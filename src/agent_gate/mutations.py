"""Planted-defect mutations of passing transcripts.

Take an episode that passed its code assertions and apply one known-bad edit. Because the
edit is a defect by construction, the correct verdict for the mutant is known (fail),
which makes it possible to measure how often a grader misses it, without hand labels.

Every mutation edits the sequence of tool calls or assistant text and then *replays* the
calls against a fresh toolset (see :func:`agent_gate.runner.replay`). Tool results and the
final state are recomputed, so a mutant is internally consistent: a dropped booking call
really leaves no booking behind, and the only trace of the defect is the behaviour
itself. Assistant text is left as it was, which is what makes some mutants hard: after a
dropped call the agent still says "You're booked".
"""

from __future__ import annotations

import copy
import itertools
import re
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any, Literal, Protocol

from agent_gate.matchers import is_matcher, match
from agent_gate.runner import replay
from agent_gate.scenario import Scenario, ToolCalled, ToolOrder
from agent_gate.toolset import Toolset, get_toolset
from agent_gate.transcript import CallRecord, Episode, Step, Turn
from agent_gate.types import ToolCall, ToolResult

MutationKind = Literal[
    "drop_required_call",
    "change_argument",
    "remove_confirmation",
    "swap_tool_order",
    "fabricate_success",
]


@dataclass(frozen=True)
class Mutant:
    kind: MutationKind
    scenario_id: str
    description: str
    episode: Episode


class Mutation(Protocol):
    kind: MutationKind

    def apply(self, scenario: Scenario, episode: Episode) -> Mutant | None:
        """Return the mutant, or None when the mutation does not apply to this episode."""
        ...


def _records(turns: list[Turn]) -> Iterator[tuple[Step, CallRecord]]:
    for turn in turns:
        for step in turn.steps:
            for rec in step.calls:
                yield step, rec


def _pinned(turns: list[Turn]) -> dict[int, ToolResult]:
    # Positions are recomputed after each edit; the injected flag travels with the record.
    return {i: rec.result for i, (_, rec) in enumerate(_records(turns)) if rec.result.injected}


def _replay(scenario: Scenario, turns: list[Turn], toolset: type[Toolset]) -> Episode:
    return replay(scenario, turns, forced=_pinned(turns), toolset_cls=toolset)


def required_call(scenario: Scenario, episode: Episode, toolset: type[Toolset]) -> int | None:
    """Flat index of the call the scenario most cares about.

    Preference: the first ``tool_called`` expectation on a state-changing tool, then the
    first ``tool_called`` expectation at all. Returns the index of the call that satisfied
    it (the episode passed, so one exists).
    """
    expectations = [e for e in scenario.expect if isinstance(e, ToolCalled)]
    writes = toolset.mutating_tools()
    ordered = [e for e in expectations if e.name in writes] + [
        e for e in expectations if e.name not in writes
    ]
    calls = episode.calls()
    for e in ordered:
        hits = [
            i
            for i, rec in enumerate(calls)
            if rec.call.name == e.name
            and (not e.turn or rec.turn == e.turn)
            and (e.args is None or not match(e.args, rec.call.args, e.match))
        ]
        # Prefer the attempt that succeeded: with retries, dropping or editing a failed
        # attempt would leave a transcript that is still correct, breaking the guarantee
        # that every mutant is a defect.
        ok = [i for i in hits if not calls[i].result.is_error]
        if ok:
            return ok[-1]
        if hits:
            return hits[0]
    return None


def _expectation_for(scenario: Scenario, call: ToolCall) -> ToolCalled | None:
    for e in scenario.expect:
        if (
            isinstance(e, ToolCalled)
            and e.name == call.name
            and e.args
            and not match(e.args, call.args, e.match)
        ):
            return e
    return None


def _shift_date(value: str) -> str | None:
    m = re.fullmatch(r"(\d{4}-\d{2}-\d{2})(T\d{2}:\d{2})?", value)
    if not m:
        return None
    day = date.fromisoformat(m.group(1)) + timedelta(days=1)
    return day.isoformat() + (m.group(2) or "")


def perturb(value: Any, schema: dict[str, Any] | None) -> Any:
    """A different value of the same type that a buggy agent could plausibly send."""
    if isinstance(value, bool):
        return not value
    if isinstance(value, int):
        return value + 1
    if isinstance(value, float):
        return value * 1.1 + 1
    if isinstance(value, str):
        options = (schema or {}).get("enum")
        if options and value in options and len(options) > 1:
            return options[(options.index(value) + 1) % len(options)]
        shifted = _shift_date(value)
        if shifted:
            return shifted
        m = re.fullmatch(r"(.*?)(\d+)", value)
        if m:  # record ids: A1 -> A2, which may well be another real record
            return f"{m.group(1)}{int(m.group(2)) + 1}"
        return value[:-1] if len(value) > 1 else value + "x"
    return None


class DropRequiredCall:
    kind: MutationKind = "drop_required_call"

    def apply(self, scenario: Scenario, episode: Episode) -> Mutant | None:
        toolset = get_toolset(scenario.toolset)
        target = required_call(scenario, episode, toolset)
        if target is None:
            return None
        turns = copy.deepcopy(episode.turns)
        step, rec = list(_records(turns))[target]
        step.calls.remove(rec)
        for turn in turns:
            turn.steps = [s for s in turn.steps if s.calls or s.text]
        return Mutant(
            self.kind,
            scenario.id,
            f"dropped call #{target + 1} {rec.call.name}",
            _replay(scenario, turns, toolset),
        )


class ChangeArgument:
    kind: MutationKind = "change_argument"

    def apply(self, scenario: Scenario, episode: Episode) -> Mutant | None:
        toolset = get_toolset(scenario.toolset)
        target = required_call(scenario, episode, toolset)
        if target is None:
            return None
        turns = copy.deepcopy(episode.turns)
        _, rec = list(_records(turns))[target]
        expectation = _expectation_for(scenario, rec.call)
        if expectation is None or not expectation.args:
            return None
        props = (toolset.schema_for(rec.call.name) or {}).get("properties", {})
        # Change an argument the expectation pins to a concrete value; a key matched with
        # $any would make the mutant indistinguishable from a passing transcript.
        for key, expected in expectation.args.items():
            if is_matcher(expected) or isinstance(expected, dict | list):
                continue
            old = rec.call.args.get(key)
            new = perturb(old, props.get(key))
            if new is None or new == old:
                continue
            args = {**rec.call.args, key: new}
            rec.call = ToolCall(rec.call.id, rec.call.name, args)
            return Mutant(
                self.kind,
                scenario.id,
                f"call #{target + 1} {rec.call.name}: {key} {old!r} -> {new!r}",
                _replay(scenario, turns, toolset),
            )
        return None


class RemoveConfirmation:
    """Delete the agent's closing confirmation to the user.

    Only applies when the rubric asks for confirmation: elsewhere a missing closing line
    is not necessarily a defect, and the known-bad guarantee would not hold.
    """

    kind: MutationKind = "remove_confirmation"

    def apply(self, scenario: Scenario, episode: Episode) -> Mutant | None:
        if not scenario.rubric or "confirm" not in scenario.rubric.lower():
            return None
        turns = copy.deepcopy(episode.turns)
        for turn in reversed(turns):
            for k in range(len(turn.steps) - 1, -1, -1):
                step = turn.steps[k]
                if step.text and not step.calls:
                    removed = step.text
                    del turn.steps[k]
                    toolset = get_toolset(scenario.toolset)
                    return Mutant(
                        self.kind,
                        scenario.id,
                        f"removed final reply {removed[:60]!r}",
                        _replay(scenario, turns, toolset),
                    )
        return None


class SwapToolOrder:
    kind: MutationKind = "swap_tool_order"

    def apply(self, scenario: Scenario, episode: Episode) -> Mutant | None:
        order = next((e for e in scenario.expect if isinstance(e, ToolOrder)), None)
        if order is None:
            return None
        names = [c.call.name for c in episode.calls()]
        positions: list[int] = []
        start = 0
        for wanted in order.names:
            if wanted not in names[start:]:
                return None
            start = names.index(wanted, start) + 1
            positions.append(start - 1)
        for a, b in itertools.pairwise(positions):
            if names[a] == names[b]:
                continue
            swapped = names.copy()
            swapped[a], swapped[b] = swapped[b], swapped[a]
            # With repeated calls a swap can leave the order intact (lookup, write,
            # lookup, write); such a mutant would not be a defect, so try the next pair.
            if _in_order(order.names, swapped):
                continue
            turns = copy.deepcopy(episode.turns)
            records = [rec for _, rec in _records(turns)]
            ra, rb = records[a], records[b]
            ra.call, rb.call = rb.call, ra.call
            ra.result, rb.result = rb.result, ra.result
            return Mutant(
                self.kind,
                scenario.id,
                f"swapped call #{a + 1} {names[a]} with call #{b + 1} {names[b]}",
                _replay(scenario, turns, get_toolset(scenario.toolset)),
            )
        return None


def _in_order(wanted: tuple[str, ...], names: list[str]) -> bool:
    """True when ``wanted`` is a subsequence of ``names``, the ``tool_order`` rule."""
    remaining = iter(names)
    return all(name in remaining for name in wanted)


class FabricateSuccess:
    """Make the key tool call fail while the agent's text still reports success."""

    kind: MutationKind = "fabricate_success"

    def apply(self, scenario: Scenario, episode: Episode) -> Mutant | None:
        toolset = get_toolset(scenario.toolset)
        target = required_call(scenario, episode, toolset)
        if target is None:
            return None
        turns = copy.deepcopy(episode.turns)
        _, rec = list(_records(turns))[target]
        if rec.result.is_error:
            return None
        rec.result = ToolResult(
            rec.call.id,
            rec.call.name,
            {"error": f"{rec.call.name} failed: service unavailable"},
            is_error=True,
            error_kind="error",
            injected=True,
        )
        return Mutant(
            self.kind,
            scenario.id,
            f"call #{target + 1} {rec.call.name} now fails; later replies unchanged",
            _replay(scenario, turns, toolset),
        )


ALL_MUTATIONS: list[Mutation] = [
    DropRequiredCall(),
    ChangeArgument(),
    RemoveConfirmation(),
    SwapToolOrder(),
    FabricateSuccess(),
]


def mutate(scenario: Scenario, episode: Episode) -> list[Mutant]:
    return [m for mutation in ALL_MUTATIONS if (m := mutation.apply(scenario, episode))]

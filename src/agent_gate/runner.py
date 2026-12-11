"""Runs a scenario against an agent, and replays recorded episodes.

``run_trial`` drives the conversation: scripted user turns, and within each turn a tool
loop that stops when the agent replies without tool calls or hits ``max_steps``.

``replay`` re-executes a (possibly edited) sequence of tool calls against a fresh
toolset. The mutation engine depends on it: after a call is dropped or an argument is
changed, the tool results and final state have to be recomputed or the mutated
transcript would be internally inconsistent and trivially detectable.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping

from agent_gate.agents.base import Agent
from agent_gate.scenario import Scenario
from agent_gate.toolset import Toolset, get_toolset
from agent_gate.transcript import CallRecord, Episode, Step, Turn
from agent_gate.types import Message, ToolResult, ToolResultsMessage, UserMessage


def run_trial(
    scenario: Scenario,
    agent: Agent,
    seed: int = 0,
    toolset_cls: type[Toolset] | None = None,
) -> Episode:
    cls = toolset_cls or get_toolset(scenario.toolset)
    toolset = cls(scenario.initial_state, faults=scenario.faults, seed=seed)
    specs = cls.specs()
    messages: list[Message] = []
    turns: list[Turn] = []
    error: str | None = None

    for t_index, user_text in enumerate(scenario.turns, start=1):
        turn = Turn(user=user_text)
        turns.append(turn)
        messages.append(UserMessage(user_text))
        for _ in range(scenario.max_steps):
            try:
                reply = agent.respond(list(messages), specs)
            except Exception as exc:  # any agent failure ends the trial, recorded not raised
                turn.stop = "agent_error"
                error = f"{type(exc).__name__}: {exc}"
                break
            messages.append(reply)
            step = Step(text=reply.text, raw=reply.raw, raw_provider=reply.raw_provider)
            turn.steps.append(step)
            if not reply.tool_calls:
                break
            results = [toolset.execute(call) for call in reply.tool_calls]
            step.calls = [
                CallRecord(call=c, result=r, turn=t_index)
                for c, r in zip(reply.tool_calls, results, strict=True)
            ]
            messages.append(ToolResultsMessage(results))
        else:
            turn.stop = "max_steps"
        if error is not None:
            break

    return Episode(turns=turns, final_state=copy.deepcopy(toolset.state), error=error)


def injected_results(turns: list[Turn]) -> dict[int, ToolResult]:
    """Results produced by scripted faults, keyed by flat call position, ready for
    ``replay(forced=...)``."""
    calls = (c for turn in turns for step in turn.steps for c in step.calls)
    return {i: c.result for i, c in enumerate(calls) if c.result.injected}


def replay(
    scenario: Scenario,
    turns: list[Turn],
    forced: Mapping[int, ToolResult] | None = None,
    toolset_cls: type[Toolset] | None = None,
    error: str | None = None,
) -> Episode:
    """Re-execute the calls in ``turns`` from the scenario's initial state.

    ``forced`` pins the result of the call at a flat position instead of executing it.
    Recorded fault results must be pinned this way, because faults are random draws and a
    replay without the same draws would diverge from what the agent actually saw.
    """
    cls = toolset_cls or get_toolset(scenario.toolset)
    toolset = cls(scenario.initial_state)
    forced = forced or {}
    position = 0
    new_turns: list[Turn] = []
    for t_index, turn in enumerate(turns, start=1):
        new_turn = Turn(user=turn.user, stop=turn.stop)
        for step in turn.steps:
            records: list[CallRecord] = []
            for rec in step.calls:
                pinned = forced.get(position)
                if pinned is not None:
                    result = ToolResult(
                        rec.call.id,
                        rec.call.name,
                        copy.deepcopy(pinned.output),
                        is_error=pinned.is_error,
                        error_kind=pinned.error_kind,
                        injected=pinned.injected,
                    )
                else:
                    result = toolset.execute(rec.call)
                records.append(CallRecord(call=rec.call, result=result, turn=t_index))
                position += 1
            # raw provider content is dropped: it no longer matches the edited history.
            new_turn.steps.append(Step(text=step.text, calls=records))
        new_turns.append(new_turn)
    return Episode(turns=new_turns, final_state=copy.deepcopy(toolset.state), error=error)

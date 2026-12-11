from agent_gate.agents.scripted import ScriptedModel, call, say
from agent_gate.assertions import evaluate
from agent_gate.runner import injected_results, replay, run_trial
from agent_gate.scenario import ToolCalled
from agent_gate.types import AssistantMessage, ToolResultsMessage
from tests.conftest import make_scenario


def good_script():
    return [
        say("", call("lookup", key="a")),
        say("Note a says 'old'. Change it to 'new'?"),
        say("", call("write", key="a", value="new")),
        say("Done, note a now says 'new'."),
    ]


def test_tool_loop_runs_until_a_text_reply(scenario):
    agent = ScriptedModel(good_script())
    ep = run_trial(scenario, agent)
    assert [c.call.name for c in ep.calls()] == ["lookup", "write"]
    assert [c.turn for c in ep.calls()] == [1, 2]
    assert ep.final_state == {"notes": {"a": "new"}}
    assert all(r.passed for r in evaluate(scenario, ep))
    # Second model call saw the tool result appended after its own tool call.
    second = agent.calls[1]
    assert isinstance(second[-2], AssistantMessage)
    assert isinstance(second[-1], ToolResultsMessage)
    assert second[-1].results[0].output == {"key": "a", "value": "old"}


def test_max_steps_ends_the_turn():
    s = make_scenario(max_steps=2, turns=[{"user": "go"}])
    agent = ScriptedModel([say("", call("lookup", key="a"))] * 5)
    ep = run_trial(s, agent)
    assert ep.turns[0].stop == "max_steps"
    assert len(ep.calls()) == 2


def test_agent_exception_is_recorded_not_raised(scenario):
    agent = ScriptedModel([say("", call("lookup", key="a"))])
    ep = run_trial(scenario, agent)
    assert ep.error is not None and "script exhausted" in ep.error
    results = evaluate(scenario, ep)
    assert results[-1].kind == "agent_error" and not results[-1].passed


def test_failure_messages_show_closest_call_and_diff(scenario):
    script = good_script()
    script[2] = say("", call("write", key="a", value="NEW", tags=["x"]))
    ep = run_trial(scenario, ScriptedModel(script))
    called, not_called, order, state = evaluate(scenario, ep)
    assert not called.passed
    assert called.diff == ["args.value: expected 'new', got 'NEW'"]
    assert "closest was call #2 (turn 2) write(key='a', value='NEW', tags=['x'])" in called.message
    # Messages count calls from 1; call_index is 0-based like tool_calls[].index.
    assert called.call_index == 1 and called.to_json()["call_index"] == 1
    assert state.call_index is None and order.call_index is None
    assert not_called.passed and order.passed
    assert not state.passed
    assert state.message == "expected notes.a == 'new', got 'NEW'"


def test_exact_mode_and_times_and_turn():
    s = make_scenario(
        expect=[
            {
                "tool_called": {
                    "name": "write",
                    "args": {"key": "a", "value": "new"},
                    "match": "exact",
                }
            },
            {"tool_called": {"name": "write", "times": 1}},
            {"tool_called": {"name": "write", "turn": 1}},
        ]
    )
    script = good_script()
    script[2] = say("", call("write", key="a", value="new", tags=[]))
    exact, times, turn = evaluate(s, run_trial(s, ScriptedModel(script)))
    assert not exact.passed and exact.diff == ["args.tags: unexpected key (value [])"]
    assert times.passed
    assert not turn.passed and "in turn(s) [2]" in turn.message
    assert turn.call_index == 1  # the matching call made in the wrong turn
    assert exact.call_index == 1 and times.call_index is None


def test_never_called_and_order_messages():
    s = make_scenario()
    script = [say("", call("write", key="a", value="new")), say("done"), say("ok")]
    ep = run_trial(s, ScriptedModel(script))
    results = evaluate(s, ep)
    order = results[2]
    assert not order.passed
    assert "expected order ['lookup', 'write']; actual sequence [write]" in order.message
    s2 = make_scenario(expect=[{"tool_called": {"name": "delete"}}])
    [never] = evaluate(s2, ep)
    assert never.message == "expected delete(), but delete was never called; calls made: [write]"


def test_order_reports_wrong_order():
    s = make_scenario(expect=[{"tool_order": ["lookup", "write"]}])
    script = [
        say("", call("write", key="a", value="x"), call("lookup", key="a")),
        say("ok"),
        say("ok"),
    ]
    [order] = evaluate(s, run_trial(s, ScriptedModel(script)))
    assert "'write' only appears before 'lookup'" in order.message


def test_final_state_missing_path_lists_keys():
    s = make_scenario(expect=[{"final_state": {"path": "notes.b", "equals": "x"}}])
    [r] = evaluate(s, run_trial(s, ScriptedModel(good_script())))
    assert "no key 'b' under notes (keys: a)" in r.message


def test_replay_reproduces_state_and_pins_faults():
    s = make_scenario(faults=[{"tool": "write", "kind": "timeout", "on_calls": [1]}])
    script = good_script()
    script.insert(3, say("", call("write", key="a", value="new")))
    ep = run_trial(s, ScriptedModel(script))
    assert ep.calls()[1].result.injected
    again = replay(s, ep.turns, forced=injected_results(ep.turns))
    assert again.final_state == ep.final_state
    assert [c.result.is_error for c in again.calls()] == [c.result.is_error for c in ep.calls()]
    # Without pinning, the timeout would not happen in replay and the results diverge.
    unpinned = replay(s, ep.turns)
    assert not unpinned.calls()[1].result.is_error


def test_tool_called_without_args_matches_any_call():
    s = make_scenario(expect=[{"tool_called": {"name": "lookup"}}])
    assert isinstance(s.expect[0], ToolCalled)
    [r] = evaluate(s, run_trial(s, ScriptedModel(good_script())))
    assert r.passed


def test_call_index_on_pass_and_on_a_banned_call():
    s = make_scenario(
        turns=[{"user": "write a"}],
        expect=[
            {"tool_called": {"name": "write", "args": {"key": "a"}}},
            {"tool_not_called": {"name": "write"}},
        ],
    )
    script = [say("", call("lookup", key="a"), call("write", key="a", value="v")), say("done")]
    called, banned = evaluate(s, run_trial(s, ScriptedModel(script)))
    assert called.passed and called.call_index == 1
    assert "matched call #2" in called.message
    assert not banned.passed and banned.call_index == 1

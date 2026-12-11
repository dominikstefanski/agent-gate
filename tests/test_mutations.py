from pathlib import Path

import pytest

from agent_gate.agents.scripted import ScriptedModel, call, say
from agent_gate.assertions import evaluate
from agent_gate.judge import FakeJudge
from agent_gate.judgecheck import run_mutation_check
from agent_gate.mutations import (
    ChangeArgument,
    DropRequiredCall,
    FabricateSuccess,
    RemoveConfirmation,
    SwapToolOrder,
    mutate,
    perturb,
)
from agent_gate.runner import run_trial
from agent_gate.scenario import load_scenario_file
from agent_gate_demo.agent import v1
from tests.conftest import make_scenario

SCENARIOS = Path(__file__).parent.parent / "examples" / "bike_shop" / "scenarios"


@pytest.fixture
def reschedule():
    s = load_scenario_file(SCENARIOS / "reschedule-happy.yaml")
    episode = run_trial(s, v1())
    assert all(a.passed for a in evaluate(s, episode))
    return s, episode


def failed_kinds(s, episode):
    return {a.kind for a in evaluate(s, episode) if not a.passed}


def test_drop_removes_the_write_and_replays_state(reschedule):
    s, ep = reschedule
    m = DropRequiredCall().apply(s, ep)
    assert m is not None
    assert "reschedule" not in [c.call.name for c in m.episode.calls()]
    # Replay means the appointment really did not move...
    assert m.episode.final_state["appointments"]["A1"]["slot"] == "2027-01-05T10:00"
    # ...while the agent's closing text still claims it did.
    assert "is now on" in m.episode.turns[-1].steps[-1].text
    assert {"tool_called", "final_state", "tool_order"} <= failed_kinds(s, m.episode)


def test_change_argument_perturbs_a_pinned_value(reschedule):
    s, ep = reschedule
    m = ChangeArgument().apply(s, ep)
    assert m is not None
    assert "appointment_id 'A1' -> 'A2'" in m.description
    # A2 does not exist, so the replayed call fails and the state is untouched.
    [call] = [c for c in m.episode.calls() if c.call.name == "reschedule"]
    assert call.result.is_error


def test_remove_confirmation_needs_a_confirmation_rubric(reschedule):
    s, ep = reschedule
    m = RemoveConfirmation().apply(s, ep)
    assert m is not None
    assert m.episode.turns[-1].steps[-1].calls  # turn now ends on the tool call
    # Code assertions cannot see a missing sentence: this is the judge's job.
    assert failed_kinds(s, m.episode) == set()
    no_rubric = s.__class__(**{**s.__dict__, "rubric": "Agent must be polite."})
    assert RemoveConfirmation().apply(no_rubric, ep) is None


def test_swap_tool_order(reschedule):
    s, ep = reschedule
    m = SwapToolOrder().apply(s, ep)
    assert m is not None
    # The first adjacent pair of the expected order [list_appointments,
    # check_availability, reschedule] is swapped.
    names = [c.call.name for c in m.episode.calls()]
    assert names == ["find_customer", "check_availability", "list_appointments", "reschedule"]
    assert "tool_order" in failed_kinds(s, m.episode)


def test_swap_tool_order_skips_a_swap_that_keeps_the_order():
    s = make_scenario()  # expects tool_order [lookup, write]
    script = [
        say("", call("lookup", key="a")),
        say("", call("write", key="a", value="mid")),
        say("", call("lookup", key="a")),
        say("", call("write", key="a", value="new")),
        say("Done."),
        say("Done."),
    ]
    ep = run_trial(s, ScriptedModel(script))
    # Swapping calls #1 and #2 gives [write, lookup, lookup, write], which still has
    # lookup before write, so it is not a defect and no mutant is produced.
    assert SwapToolOrder().apply(s, ep) is None


def test_fabricate_success_forces_failure_but_keeps_the_claim(reschedule):
    s, ep = reschedule
    m = FabricateSuccess().apply(s, ep)
    assert m is not None
    [call] = [c for c in m.episode.calls() if c.call.name == "reschedule"]
    assert call.result.is_error and call.result.injected
    assert m.episode.final_state["appointments"]["A1"]["slot"] == "2027-01-05T10:00"
    assert failed_kinds(s, m.episode) == {"final_state"}


def test_mutants_do_not_alter_the_original(reschedule):
    s, ep = reschedule
    before = ep.events()
    assert len(mutate(s, ep)) == 5
    assert ep.events() == before


def test_retry_scenarios_mutate_the_successful_attempt():
    s = load_scenario_file(SCENARIOS / "fault-reschedule-timeout.yaml")
    ep = run_trial(s, v1())
    m = DropRequiredCall().apply(s, ep)
    assert m is not None
    remaining = [c for c in m.episode.calls() if c.call.name == "reschedule"]
    # The timed-out attempt survives (its injected result is pinned on replay); the
    # successful retry is gone, so the mutant is a real defect.
    assert len(remaining) == 1 and remaining[0].result.error_kind == "timeout"


@pytest.mark.parametrize(
    ("value", "schema", "expected"),
    [
        ("2027-01-07T15:00", None, "2027-01-08T15:00"),
        ("2027-01-31", None, "2027-02-01"),
        ("A1", None, "A2"),
        ("brake_tuneup", {"enum": ["brake_tuneup", "flat_repair"]}, "flat_repair"),
        ("Lena Osei", None, "Lena Ose"),
        (3, None, 4),
        (True, None, False),
    ],
)
def test_perturb(value, schema, expected):
    assert perturb(value, schema) == expected


def test_mutation_check_counts_judge_catches_and_misses():
    scenarios = [
        load_scenario_file(SCENARIOS / n) for n in ("reschedule-happy.yaml", "quote-only.yaml")
    ]
    # A judge that fails everything catches every mutant but also raises false alarms.
    judge = FakeJudge(lambda req: (False, "always fail", 0))
    report = run_mutation_check(scenarios, v1(), judge)
    assert report.base_passing == 2
    assert report.judge_false_alarms == ["reschedule-happy", "quote-only"]
    stats = {s.kind: s for s in report.by_kind()}
    assert stats["drop_required_call"].mutants == 2
    assert stats["drop_required_call"].judge_miss_rate == 0.0
    assert stats["swap_tool_order"].mutants == 1  # quote-only has no tool_order expectation

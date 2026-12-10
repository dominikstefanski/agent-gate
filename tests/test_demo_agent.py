"""The demo's claims, pinned: v1 passes everything, v2 and v3 fail where their bugs are."""

from pathlib import Path

import pytest

from agent_gate.assertions import evaluate
from agent_gate.runner import run_trial
from agent_gate.scenario import load_scenarios
from agent_gate.toolset import trial_seed
from agent_gate_demo.agent import make_agent

SCENARIOS, _ = load_scenarios(
    [Path(__file__).parent.parent / "examples" / "bike_shop" / "scenarios"]
)


def failing(variant):
    agent = make_agent(variant)
    out = set()
    for s in SCENARIOS:
        for t in range(3):
            ep = run_trial(s, agent, seed=trial_seed(0, s.id, t))
            if not all(a.passed for a in evaluate(s, ep)):
                out.add(s.id)
    return out


def test_suite_size():
    assert 20 <= len(SCENARIOS) <= 30


def test_v1_passes_every_scenario():
    assert failing("v1") == set()


def test_v2_fails_only_booking_scenarios():
    bad = failing("v2")
    assert "book-brake-happy" in bad
    assert all(s.startswith(("book-", "quote-then-book", "fault-availability")) for s in bad)
    assert not any(s.startswith(("reschedule-", "cancel-")) for s in bad)


def test_v3_fails_booking_and_rescheduling_but_not_cancelling():
    bad = failing("v3")
    assert {"book-brake-happy", "reschedule-happy", "book-customer-declines"} <= bad
    assert not any(s.startswith("cancel-") for s in bad)


@pytest.mark.parametrize("variant", ["v1", "v2", "v3"])
def test_reference_agent_is_deterministic(variant):
    s = next(s for s in SCENARIOS if s.id == "fault-availability-flaky")
    a, b = make_agent(variant), make_agent(variant)
    assert run_trial(s, a, seed=5).events() == run_trial(s, b, seed=5).events()


def test_concurrent_trials_match_sequential_trials():
    from agent_gate.suite import run_suite

    subset = [s for s in SCENARIOS if s.id.startswith(("fault-", "reschedule-"))]
    seq = run_suite(subset, make_agent("v1"), trials=4, concurrency=1)
    par = run_suite(subset, make_agent("v1"), trials=4, concurrency=4)
    key = lambda r: [(t.scenario_id, t.trial, t.status, t.episode.events()) for t in r.trials]  # noqa: E731
    assert key(seq) == key(par)

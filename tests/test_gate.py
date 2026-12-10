import pytest

from agent_gate.agents.scripted import call, say
from agent_gate.assertions import AssertionResult
from agent_gate.gate import (
    GateConfig,
    Outcome,
    classify,
    counts_as_pass,
    decide,
    trial_counts_as_pass,
)
from agent_gate.judge import FakeJudge, Verdict
from agent_gate.suite import run_suite
from tests.conftest import make_scenario

OK = AssertionResult("x", True, "ok")
BAD = AssertionResult("x", False, "bad")


@pytest.mark.parametrize(
    ("assertions", "verdict", "expected"),
    [
        ([OK], None, ("pass", None)),
        ([OK, BAD], None, ("fail", None)),
        ([OK], Verdict(True, ""), ("pass", None)),
        ([BAD], Verdict(False, ""), ("fail", None)),
        ([OK], Verdict(False, ""), ("disputed", "code_pass_judge_fail")),
        ([BAD], Verdict(True, ""), ("disputed", "code_fail_judge_pass")),
        ([OK], Verdict(None, "", error="boom"), ("judge_error", None)),
        ([BAD], Verdict(None, "", error="boom"), ("fail", None)),
    ],
)
def test_classify(assertions, verdict, expected):
    assert classify(assertions, verdict) == expected


def test_disagreement_policies():
    assert not counts_as_pass("disputed", "code_pass_judge_fail", "fail")
    assert counts_as_pass("disputed", "code_pass_judge_fail", "code")
    assert not counts_as_pass("disputed", "code_pass_judge_fail", "judge")
    assert counts_as_pass("disputed", "code_fail_judge_pass", "judge")
    assert not counts_as_pass("judge_error", None, "code")


def outcomes(sid, passes, fails):
    return [Outcome(sid, "pass", None)] * passes + [Outcome(sid, "fail", None)] * fails


def test_gate_uses_lower_bound_not_point_estimate():
    cfg = GateConfig(min_lower_bound=0.5, suite_min_lower_bound=0.0)
    # 3/3 is a 100% pass rate but the interval is wide: lower bound 0.44.
    assert not decide(outcomes("a", 3, 0), cfg).passed
    assert decide(outcomes("a", 5, 0), cfg).passed  # lower bound 0.57


def test_one_bad_scenario_fails_the_gate_even_if_suite_is_fine():
    cfg = GateConfig(min_lower_bound=0.5, suite_min_lower_bound=0.8)
    items = []
    for i in range(24):
        items += outcomes(f"s{i}", 5, 0)
    items += outcomes("broken", 0, 5)
    result = decide(items, cfg)
    assert result.suite_interval.low > 0.9  # pooled, the suite looks healthy
    assert not result.passed
    assert result.reasons == ["broken: 0/5 passed, lower bound 0.000 < 0.5"]


def test_run_suite_flags_disagreement_and_respects_policy():
    s = make_scenario(turns=[{"user": "update a"}], expect=[{"tool_called": {"name": "write"}}])
    script = [say("", call("write", key="a", value="new")), say("done")]

    class Fresh:
        """Replays the script from the start of every trial."""

        label = "scripted"

        def respond(self, messages, tools):
            return script[sum(1 for m in messages if m.role == "assistant")]

    judge = FakeJudge(lambda req: (False, "no confirmation", len(req.events) - 1))
    strict = run_suite([s], Fresh(), judge=judge, trials=5, gate_config=GateConfig(0.5, 0.5))
    assert {t.status for t in strict.trials} == {"disputed"}
    assert not strict.gate.passed
    lenient = run_suite(
        [s],
        Fresh(),
        judge=judge,
        trials=5,
        gate_config=GateConfig(0.5, 0.5, on_disagreement="code"),
    )
    assert lenient.gate.passed
    assert lenient.gate.scenarios[0].disputed == 5


def judge_error_outcomes():
    return outcomes("a", 5, 0) + [Outcome("a", "judge_error", None)] * 5


def test_judge_errors_error_mode_excludes_and_marks_incomplete():
    r = decide(judge_error_outcomes(), GateConfig(suite_min_lower_bound=0.0))
    s = r.scenarios[0]
    assert (s.trials, s.graded, s.passes, s.judge_errors) == (10, 5, 5, 5)
    assert s.pass_rate == 1.0
    assert (r.suite_trials, r.suite_graded) == (10, 5)
    assert r.incomplete and not r.passed
    assert "no judge verdict" in r.reasons[0]


def test_judge_errors_ignore_mode_gates_on_graded_trials_only():
    cfg = GateConfig(suite_min_lower_bound=0.0, judge_errors="ignore")
    r = decide(judge_error_outcomes(), cfg)
    assert r.passed and not r.incomplete
    assert r.scenarios[0].interval == decide(outcomes("a", 5, 0), cfg).scenarios[0].interval


def test_judge_errors_fail_mode_counts_failures():
    cfg = GateConfig(suite_min_lower_bound=0.0, judge_errors="fail")
    r = decide(judge_error_outcomes(), cfg)
    s = r.scenarios[0]
    assert (s.graded, s.passes) == (10, 5)
    assert not r.incomplete and not r.passed  # 5/10 lower bound 0.237 < 0.5
    assert r.reasons == ["a: 5/10 passed, lower bound 0.237 < 0.5"]


def test_scenario_with_nothing_graded_cannot_pass_under_ignore():
    cfg = GateConfig(suite_min_lower_bound=0.0, judge_errors="ignore")
    r = decide([Outcome("a", "judge_error", None)] * 3, cfg)
    assert not r.passed
    assert r.reasons == ["a: no trial was graded (3 judge error(s))"]


@pytest.mark.parametrize(
    ("status", "disagreement", "on_disagreement", "judge_errors", "expected"),
    [
        ("pass", None, "fail", "error", True),
        ("fail", None, "code", "fail", False),
        ("disputed", "code_pass_judge_fail", "fail", "error", False),
        ("disputed", "code_pass_judge_fail", "code", "error", True),
        ("disputed", "code_pass_judge_fail", "judge", "error", False),
        ("disputed", "code_fail_judge_pass", "judge", "error", True),
        ("disputed", "code_fail_judge_pass", "code", "error", False),
        ("judge_error", None, "code", "error", None),
        ("judge_error", None, "code", "ignore", None),
        ("judge_error", None, "code", "fail", False),
    ],
)
def test_trial_counts_as_pass(status, disagreement, on_disagreement, judge_errors, expected):
    cfg = GateConfig(on_disagreement=on_disagreement, judge_errors=judge_errors)
    assert trial_counts_as_pass(status, disagreement, cfg) is expected

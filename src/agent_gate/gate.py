"""Turning trial outcomes into a release decision.

A trial is graded twice when the scenario has a rubric: once by code assertions and once
by the judge. When they disagree the trial is marked ``disputed`` instead of being
AND-ed into a plain fail, so a reviewer can see that the two graders saw different
things. How disputes count toward the gate is a policy choice (``on_disagreement``).

A trial whose code assertions passed but whose judge produced no verdict is
``judge_error``: it is unconfirmed, neither a pass nor a fail. ``judge_errors`` decides
what the gate does with those trials: ``error`` (default) leaves them out of the
statistics and reports the run as incomplete, ``ignore`` leaves them out and gates on the
rest, ``fail`` counts them as failures.

The gate never looks at a single run. Each scenario's pass rate gets a Wilson interval
and the gate compares the interval's lower bound with a threshold, so "passed 3 of 3"
does not clear a bar that "passed 30 of 30" does.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

from agent_gate.assertions import AssertionResult
from agent_gate.judge import Verdict
from agent_gate.stats import Interval, wilson_interval

TrialStatus = Literal["pass", "fail", "disputed", "judge_error"]
Disagreement = Literal["code_pass_judge_fail", "code_fail_judge_pass"]
DisagreementPolicy = Literal["fail", "code", "judge"]
JudgeErrorPolicy = Literal["fail", "error", "ignore"]


def classify(
    assertions: Sequence[AssertionResult], verdict: Verdict | None
) -> tuple[TrialStatus, Disagreement | None]:
    code_passed = all(a.passed for a in assertions)
    if verdict is None:
        return ("pass" if code_passed else "fail"), None
    if verdict.passed is None:
        # Without a verdict, a code failure is still a failure; a code pass is unconfirmed.
        return ("judge_error" if code_passed else "fail"), None
    if verdict.passed == code_passed:
        return ("pass" if code_passed else "fail"), None
    return "disputed", ("code_pass_judge_fail" if code_passed else "code_fail_judge_pass")


def counts_as_pass(
    status: TrialStatus, disagreement: Disagreement | None, policy: DisagreementPolicy
) -> bool:
    if status == "pass":
        return True
    if status != "disputed":
        return False
    if policy == "code":
        return disagreement == "code_pass_judge_fail"
    if policy == "judge":
        return disagreement == "code_fail_judge_pass"
    return False


@dataclass(frozen=True)
class GateConfig:
    min_lower_bound: float = 0.5  # per scenario
    suite_min_lower_bound: float = 0.8  # all trials pooled
    confidence: float = 0.95
    on_disagreement: DisagreementPolicy = "fail"
    judge_errors: JudgeErrorPolicy = "error"


def trial_counts_as_pass(
    status: TrialStatus, disagreement: Disagreement | None, config: GateConfig
) -> bool | None:
    """How one trial counts toward the gate: True/False, or None when it is left out.

    A ``judge_error`` trial is left out of the numerator and the denominator unless
    ``judge_errors`` is ``fail``, where it counts as a failure. Every other trial is in the
    denominator and counts as a pass per ``counts_as_pass``. ``decide`` uses this, and
    results.json writes its value per trial as ``counts_as_pass``.
    """
    if status == "judge_error" and config.judge_errors != "fail":
        return None
    return counts_as_pass(status, disagreement, config.on_disagreement)


@dataclass(frozen=True)
class ScenarioSummary:
    scenario_id: str
    trials: int  # all trials run, including any whose judge errored
    passes: int
    disputed: int
    judge_errors: int
    interval: Interval
    gate_passed: bool
    graded: int = -1  # trials in the Wilson denominator; -1 means "all of them"

    def __post_init__(self) -> None:
        if self.graded < 0:
            object.__setattr__(self, "graded", self.trials)

    @property
    def pass_rate(self) -> float:
        return self.passes / self.graded if self.graded else 0.0


@dataclass(frozen=True)
class GateResult:
    passed: bool
    scenarios: list[ScenarioSummary]
    suite_trials: int
    suite_passes: int
    suite_interval: Interval
    reasons: list[str] = field(default_factory=list)
    # True when a required judge verdict is missing and judge_errors == "error": the run
    # could not be graded, which is an eval problem, not a regression.
    incomplete: bool = False
    suite_graded: int = -1

    def __post_init__(self) -> None:
        if self.suite_graded < 0:
            object.__setattr__(self, "suite_graded", self.suite_trials)


@dataclass(frozen=True)
class Outcome:
    scenario_id: str
    status: TrialStatus
    disagreement: Disagreement | None


def decide(outcomes: Sequence[Outcome], config: GateConfig) -> GateResult:
    by_scenario: dict[str, list[Outcome]] = {}
    for o in outcomes:
        by_scenario.setdefault(o.scenario_id, []).append(o)

    summaries: list[ScenarioSummary] = []
    reasons: list[str] = []
    total = graded_total = passes_total = errored_total = 0
    for sid, items in by_scenario.items():
        errored = sum(o.status == "judge_error" for o in items)
        errored_total += errored
        # Under "error" and "ignore" an errored trial is unconfirmed, so it is in neither
        # the numerator nor the denominator; under "fail" it stays in as a failure.
        counted = [trial_counts_as_pass(o.status, o.disagreement, config) for o in items]
        graded_items = [c for c in counted if c is not None]
        passes = sum(graded_items)
        ci = wilson_interval(passes, len(graded_items), config.confidence)
        ok = ci.low >= config.min_lower_bound
        if not graded_items:
            ok = False
            reasons.append(f"{sid}: no trial was graded ({errored} judge error(s))")
        elif not ok:
            reasons.append(
                f"{sid}: {passes}/{len(graded_items)} passed, lower bound {ci.low:.3f}"
                f" < {config.min_lower_bound}"
            )
        summaries.append(
            ScenarioSummary(
                scenario_id=sid,
                trials=len(items),
                passes=passes,
                disputed=sum(o.status == "disputed" for o in items),
                judge_errors=errored,
                interval=ci,
                gate_passed=ok,
                graded=len(graded_items),
            )
        )
        total += len(items)
        graded_total += len(graded_items)
        passes_total += passes

    suite_ci = wilson_interval(passes_total, graded_total, config.confidence)
    if graded_total and suite_ci.low < config.suite_min_lower_bound:
        reasons.append(
            f"suite: {passes_total}/{graded_total} passed, lower bound {suite_ci.low:.3f}"
            f" < {config.suite_min_lower_bound}"
        )
    if total == 0:
        reasons.append("no trials were run")
    incomplete = errored_total > 0 and config.judge_errors == "error"
    if incomplete:
        reasons.insert(
            0,
            f"{errored_total} trial(s) have no judge verdict (judge error); the gate cannot"
            " decide. Fix the judge or rerun, or pass --judge-errors fail|ignore",
        )
    return GateResult(
        passed=not reasons,
        scenarios=summaries,
        suite_trials=total,
        suite_passes=passes_total,
        suite_interval=suite_ci,
        reasons=reasons,
        incomplete=incomplete,
        suite_graded=graded_total,
    )

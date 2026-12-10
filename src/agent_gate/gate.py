"""Turning trial outcomes into a release decision.

A trial is graded twice when the scenario has a rubric: once by code assertions and once
by the judge. When they disagree the trial is marked ``disputed`` instead of being
AND-ed into a plain fail, so a reviewer can see that the two graders saw different
things. How disputes count toward the gate is a policy choice (``on_disagreement``).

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


@dataclass(frozen=True)
class ScenarioSummary:
    scenario_id: str
    trials: int
    passes: int
    disputed: int
    judge_errors: int
    interval: Interval
    gate_passed: bool

    @property
    def pass_rate(self) -> float:
        return self.passes / self.trials if self.trials else 0.0


@dataclass(frozen=True)
class GateResult:
    passed: bool
    scenarios: list[ScenarioSummary]
    suite_trials: int
    suite_passes: int
    suite_interval: Interval
    reasons: list[str] = field(default_factory=list)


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
    total = passes_total = 0
    for sid, items in by_scenario.items():
        passes = sum(
            counts_as_pass(o.status, o.disagreement, config.on_disagreement) for o in items
        )
        ci = wilson_interval(passes, len(items), config.confidence)
        ok = ci.low >= config.min_lower_bound
        if not ok:
            reasons.append(
                f"{sid}: {passes}/{len(items)} passed, lower bound {ci.low:.3f}"
                f" < {config.min_lower_bound}"
            )
        summaries.append(
            ScenarioSummary(
                scenario_id=sid,
                trials=len(items),
                passes=passes,
                disputed=sum(o.status == "disputed" for o in items),
                judge_errors=sum(o.status == "judge_error" for o in items),
                interval=ci,
                gate_passed=ok,
            )
        )
        total += len(items)
        passes_total += passes

    suite_ci = wilson_interval(passes_total, total, config.confidence)
    if suite_ci.low < config.suite_min_lower_bound:
        reasons.append(
            f"suite: {passes_total}/{total} passed, lower bound {suite_ci.low:.3f}"
            f" < {config.suite_min_lower_bound}"
        )
    if total == 0:
        reasons.append("no trials were run")
    return GateResult(
        passed=not reasons,
        scenarios=summaries,
        suite_trials=total,
        suite_passes=passes_total,
        suite_interval=suite_ci,
        reasons=reasons,
    )

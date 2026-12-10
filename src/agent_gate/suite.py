"""Running a suite: every scenario, N trials each, graded and gated."""

from __future__ import annotations

import uuid
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from agent_gate.agents.base import Agent
from agent_gate.assertions import AssertionResult, evaluate
from agent_gate.gate import (
    Disagreement,
    GateConfig,
    GateResult,
    Outcome,
    TrialStatus,
    classify,
    decide,
)
from agent_gate.judge import Judge, JudgeRequest, Verdict
from agent_gate.runner import run_trial
from agent_gate.scenario import Scenario
from agent_gate.toolset import trial_seed
from agent_gate.transcript import Episode


@dataclass
class TrialResult:
    scenario_id: str
    trial: int
    seed: int
    episode: Episode
    assertions: list[AssertionResult]
    verdict: Verdict | None
    status: TrialStatus
    disagreement: Disagreement | None

    @property
    def code_passed(self) -> bool:
        return all(a.passed for a in self.assertions)


@dataclass
class RunResult:
    run_id: str
    started_at: str
    finished_at: str
    agent_label: str
    judge_label: str | None
    trials_per_scenario: int
    base_seed: int
    scenarios: list[Scenario]
    trials: list[TrialResult]
    gate: GateResult
    gate_config: GateConfig
    metadata: dict[str, Any] = field(default_factory=dict)


def judge_request(scenario: Scenario, episode: Episode) -> JudgeRequest:
    assert scenario.rubric is not None
    return JudgeRequest(
        scenario_id=scenario.id,
        description=scenario.description,
        rubric=scenario.rubric,
        events=episode.events(),
    )


def grade_trial(
    scenario: Scenario, trial: int, seed: int, episode: Episode, judge: Judge | None
) -> TrialResult:
    assertions = evaluate(scenario, episode)
    verdict = None
    if judge is not None and scenario.rubric:
        verdict = judge.grade(judge_request(scenario, episode))
    status, disagreement = classify(assertions, verdict)
    return TrialResult(scenario.id, trial, seed, episode, assertions, verdict, status, disagreement)


def run_suite(
    scenarios: Sequence[Scenario],
    agent: Agent,
    *,
    judge: Judge | None = None,
    trials: int = 5,
    base_seed: int = 0,
    gate_config: GateConfig | None = None,
    concurrency: int = 1,
    progress: Callable[[TrialResult], None] | None = None,
) -> RunResult:
    if trials < 1:
        raise ValueError("trials must be >= 1")
    config = gate_config or GateConfig()
    started = datetime.now(UTC)
    jobs = [(s, t, trial_seed(base_seed, s.id, t)) for s in scenarios for t in range(trials)]

    def work(job: tuple[Scenario, int, int]) -> TrialResult:
        scenario, t, seed = job
        result = grade_trial(scenario, t, seed, run_trial(scenario, agent, seed=seed), judge)
        if progress:
            progress(result)
        return result

    if concurrency > 1:
        # Threads, not processes: trials are I/O-bound on model calls, and each trial has
        # its own toolset instance, so there is no shared mutable state to protect.
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            results = list(pool.map(work, jobs))
    else:
        results = [work(j) for j in jobs]

    gate = decide([Outcome(r.scenario_id, r.status, r.disagreement) for r in results], config)
    return RunResult(
        run_id=uuid.uuid4().hex[:12],
        started_at=started.isoformat(timespec="seconds"),
        finished_at=datetime.now(UTC).isoformat(timespec="seconds"),
        agent_label=agent.label,
        judge_label=judge.label if judge else None,
        trials_per_scenario=trials,
        base_seed=base_seed,
        scenarios=list(scenarios),
        trials=results,
        gate=gate,
        gate_config=config,
    )

"""Serialisation of a run to the JSON results format.

The format is versioned (``schema_version``) and described by
``schema/results.schema.json``; ``docs/results-schema.md`` explains each field. A test
validates real output against the schema so the two cannot drift apart silently.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from agent_gate.gate import GateConfig, trial_counts_as_pass
from agent_gate.matchers import MISSING
from agent_gate.scenario import FinalState, Scenario, ToolCalled, ToolNotCalled, ToolOrder
from agent_gate.suite import RunResult, TrialResult

SCHEMA_VERSION = "1.0"


def _expectation_json(e: Any) -> dict[str, Any]:
    if isinstance(e, ToolCalled):
        body = {"name": e.name, "args": e.args, "match": e.match, "turn": e.turn, "times": e.times}
        return {"tool_called": {k: v for k, v in body.items() if v is not None}}
    if isinstance(e, ToolNotCalled):
        return {"tool_not_called": {k: v for k, v in {"name": e.name, "args": e.args}.items() if v}}
    if isinstance(e, ToolOrder):
        return {"tool_order": list(e.names)}
    assert isinstance(e, FinalState)
    if e.absent:
        return {"final_state": {"path": e.path, "absent": True}}
    return {"final_state": {"path": e.path, "equals": None if e.equals is MISSING else e.equals}}


def scenario_json(s: Scenario) -> dict[str, Any]:
    return {
        "id": s.id,
        "description": s.description,
        "toolset": s.toolset,
        "source": s.source,
        "tags": list(s.tags),
        "turns": list(s.turns),
        "rubric": s.rubric,
        "expect": [_expectation_json(e) for e in s.expect],
    }


def trial_json(t: TrialResult, config: GateConfig | None = None) -> dict[str, Any]:
    config = config or GateConfig()
    return {
        "scenario_id": t.scenario_id,
        "trial": t.trial,
        "seed": t.seed,
        "status": t.status,
        "disagreement": t.disagreement,
        "code_passed": t.code_passed,
        "counts_as_pass": trial_counts_as_pass(t.status, t.disagreement, config),
        "error": t.episode.error,
        "transcript": t.episode.events(),
        "tool_calls": [
            {
                "index": i,
                "turn": c.turn,
                "id": c.call.id,
                "name": c.call.name,
                "args": c.call.args,
                "result": c.result.output,
                "is_error": c.result.is_error,
                "error_kind": c.result.error_kind,
                "injected_fault": c.result.injected,
            }
            for i, c in enumerate(t.episode.calls())
        ],
        "final_state": t.episode.final_state,
        "assertions": [a.to_json() for a in t.assertions],
        "judge_verdict": t.verdict.to_json() if t.verdict else None,
    }


def run_json(run: RunResult) -> dict[str, Any]:
    summaries = {s.scenario_id: s for s in run.gate.scenarios}
    scenarios = []
    for s in run.scenarios:
        doc = scenario_json(s)
        sm = summaries[s.id]
        doc["summary"] = {
            "trials": sm.trials,
            "passes": sm.passes,
            "pass_rate": sm.pass_rate,
            "ci_low": sm.interval.low,
            "ci_high": sm.interval.high,
            "graded": sm.graded,
            "disputed": sm.disputed,
            "judge_errors": sm.judge_errors,
            "gate_passed": sm.gate_passed,
        }
        scenarios.append(doc)
    g = run.gate
    cfg = run.gate_config
    return {
        "schema_version": SCHEMA_VERSION,
        "run_id": run.run_id,
        "started_at": run.started_at,
        "finished_at": run.finished_at,
        "agent": {"label": run.agent_label},
        "judge": {"label": run.judge_label} if run.judge_label else None,
        "config": {
            "trials_per_scenario": run.trials_per_scenario,
            "base_seed": run.base_seed,
            "gate": {
                "min_lower_bound": cfg.min_lower_bound,
                "suite_min_lower_bound": cfg.suite_min_lower_bound,
                "confidence": cfg.confidence,
                "on_disagreement": cfg.on_disagreement,
                "judge_errors": cfg.judge_errors,
            },
        },
        "gate": {
            "passed": g.passed,
            "incomplete": g.incomplete,
            "reasons": g.reasons,
            "suite": {
                "trials": g.suite_trials,
                "passes": g.suite_passes,
                "graded": g.suite_graded,
                "pass_rate": g.suite_passes / g.suite_graded if g.suite_graded else 0.0,
                "ci_low": g.suite_interval.low,
                "ci_high": g.suite_interval.high,
            },
        },
        "scenarios": scenarios,
        "trials": [trial_json(t, cfg) for t in run.trials],
        "metadata": run.metadata,
    }


def write_json(run: RunResult, path: Path) -> dict[str, Any]:
    doc = run_json(run)
    path.write_text(json.dumps(doc, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    return doc

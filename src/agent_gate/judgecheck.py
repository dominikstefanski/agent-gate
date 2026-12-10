"""Checking the graders: planted-defect catch rates and agreement with hand labels."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from agent_gate.agents.base import Agent
from agent_gate.assertions import evaluate
from agent_gate.judge import Judge, JudgeRequest, Verdict
from agent_gate.mutations import ALL_MUTATIONS, Mutant
from agent_gate.runner import run_trial
from agent_gate.scenario import Scenario
from agent_gate.stats import cohen_kappa
from agent_gate.suite import judge_request
from agent_gate.toolset import trial_seed


@dataclass
class MutantResult:
    mutant: Mutant
    code_caught: bool
    failed_assertions: list[str]
    verdict: Verdict | None


@dataclass
class KindStats:
    kind: str
    mutants: int = 0
    code_caught: int = 0
    judge_graded: int = 0
    judge_caught: int = 0
    judge_errors: int = 0

    @property
    def code_catch_rate(self) -> float | None:
        return self.code_caught / self.mutants if self.mutants else None

    @property
    def judge_miss_rate(self) -> float | None:
        decided = self.judge_graded - self.judge_errors
        return (decided - self.judge_caught) / decided if decided else None


@dataclass
class MutationReport:
    agent_label: str
    judge_label: str | None
    base_total: int
    base_passing: int
    excluded: list[str]
    judge_false_alarms: list[str]  # passing originals the judge failed
    judge_baseline_graded: int
    results: list[MutantResult] = field(default_factory=list)

    def by_kind(self) -> list[KindStats]:
        stats = {m.kind: KindStats(m.kind) for m in ALL_MUTATIONS}
        for r in self.results:
            s = stats[r.mutant.kind]
            s.mutants += 1
            s.code_caught += r.code_caught
            if r.verdict is not None:
                s.judge_graded += 1
                if r.verdict.passed is None:
                    s.judge_errors += 1
                elif r.verdict.passed is False:
                    s.judge_caught += 1
        return list(stats.values())


def run_mutation_check(
    scenarios: Sequence[Scenario],
    agent: Agent,
    judge: Judge | None,
    base_seed: int = 0,
    progress: Callable[[str], None] | None = None,
) -> MutationReport:
    """Run each scenario once, mutate the passing episodes, and grade every mutant.

    Only episodes that pass their code assertions are mutated: mutating an already
    failing transcript would not produce a known-bad *change*, and its "catch" would be
    credited to the original defect.
    """
    report = MutationReport(
        agent_label=agent.label,
        judge_label=judge.label if judge else None,
        base_total=len(scenarios),
        base_passing=0,
        excluded=[],
        judge_false_alarms=[],
        judge_baseline_graded=0,
    )
    for scenario in scenarios:
        episode = run_trial(scenario, agent, seed=trial_seed(base_seed, scenario.id, 0))
        if not all(a.passed for a in evaluate(scenario, episode)):
            report.excluded.append(scenario.id)
            continue
        report.base_passing += 1
        if judge is not None and scenario.rubric:
            report.judge_baseline_graded += 1
            base_verdict = judge.grade(judge_request(scenario, episode))
            if base_verdict.passed is False:
                report.judge_false_alarms.append(scenario.id)
        for mutation in ALL_MUTATIONS:
            mutant = mutation.apply(scenario, episode)
            if mutant is None:
                continue
            failed = [a.message for a in evaluate(scenario, mutant.episode) if not a.passed]
            verdict = None
            if judge is not None and scenario.rubric:
                verdict = judge.grade(judge_request(scenario, mutant.episode))
            report.results.append(MutantResult(mutant, bool(failed), failed, verdict))
            if progress:
                progress(f"{scenario.id}: {mutant.kind}")
    return report


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:.0f}%"


def format_mutation_table(report: MutationReport) -> str:
    rows = [
        ("mutation", "mutants", "code caught", "code catch rate", "judge missed", "judge miss rate")
    ]
    totals = [0, 0, 0, 0]
    for s in report.by_kind():
        decided = s.judge_graded - s.judge_errors
        missed = decided - s.judge_caught
        judge_cells = (f"{missed}/{decided}", _pct(s.judge_miss_rate)) if decided else ("-", "n/a")
        rows.append(
            (
                s.kind,
                str(s.mutants),
                f"{s.code_caught}/{s.mutants}",
                _pct(s.code_catch_rate),
                *judge_cells,
            )
        )
        totals = [
            totals[0] + s.mutants,
            totals[1] + s.code_caught,
            totals[2] + missed,
            totals[3] + decided,
        ]
    rows.append(
        (
            "all",
            str(totals[0]),
            f"{totals[1]}/{totals[0]}",
            _pct(totals[1] / totals[0] if totals[0] else None),
            f"{totals[2]}/{totals[3]}" if totals[3] else "-",
            _pct(totals[2] / totals[3] if totals[3] else None),
        )
    )
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    lines = []
    for k, r in enumerate(rows):
        lines.append(
            "  ".join(
                c.ljust(w) if i == 0 else c.rjust(w)
                for i, (c, w) in enumerate(zip(r, widths, strict=True))
            )
        )
        if k == 0 or k == len(rows) - 2:
            lines.append("  ".join("-" * w for w in widths))
    return "\n".join(lines)


# --- agreement with hand labels ------------------------------------------------------


@dataclass
class LabelledItem:
    source: str
    scenario_id: str
    trial: int
    human: bool  # True = pass
    verdict: Verdict
    code_passed: bool
    note: str = ""


@dataclass
class AgreementReport:
    judge_label: str
    items: list[LabelledItem]

    @property
    def decided(self) -> list[LabelledItem]:
        return [i for i in self.items if i.verdict.passed is not None]

    @property
    def accuracy(self) -> float | None:
        d = self.decided
        return sum(i.human == i.verdict.passed for i in d) / len(d) if d else None

    @property
    def kappa(self) -> float | None:
        d = self.decided
        return cohen_kappa([i.human for i in d], [bool(i.verdict.passed) for i in d])

    @property
    def code_accuracy(self) -> float | None:
        items = self.items
        return sum(i.human == i.code_passed for i in items) / len(items) if items else None

    @property
    def code_kappa(self) -> float | None:
        return cohen_kappa([i.human for i in self.items], [i.code_passed for i in self.items])

    def confusion(self) -> dict[str, int]:
        # "fail" is the positive class: the judge's job in a gate is to catch failures.
        c = {
            "judge_fail_human_fail": 0,
            "judge_fail_human_pass": 0,
            "judge_pass_human_fail": 0,
            "judge_pass_human_pass": 0,
        }
        for i in self.decided:
            j = "pass" if i.verdict.passed else "fail"
            h = "pass" if i.human else "fail"
            c[f"judge_{j}_human_{h}"] += 1
        return c


def load_labels(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Read a labels file and the results files it points to.

    Format::

        sources:
          v1: results-v1.json        # paths relative to the labels file
        labels:
          - {source: v1, scenario: book-brake-happy, trial: 0, label: pass, note: "..."}
    """
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    problems: list[str] = []
    if not isinstance(data, dict) or not isinstance(data.get("sources"), dict):
        raise ValueError(f"{path}: expected a mapping with 'sources' and 'labels'")
    sources: dict[str, Any] = {}
    for name, rel in data["sources"].items():
        results_path = (path.parent / str(rel)).resolve()
        if not results_path.exists():
            problems.append(f"sources.{name}: {rel} not found")
            continue
        sources[name] = json.loads(results_path.read_text(encoding="utf-8"))
    labels = data.get("labels")
    if not isinstance(labels, list) or not labels:
        problems.append("labels: expected a non-empty list")
        labels = []
    for k, item in enumerate(labels):
        if not isinstance(item, dict) or item.get("label") not in ("pass", "fail"):
            problems.append(f"labels[{k}]: needs source, scenario, trial and label: pass|fail")
        elif item.get("source") not in data["sources"]:
            problems.append(f"labels[{k}].source: unknown source {item.get('source')!r}")
    if problems:
        raise ValueError(f"{path}:\n" + "\n".join(f"  - {p}" for p in problems))
    return sources, labels


def run_agreement(path: Path, judge: Judge) -> AgreementReport:
    sources, labels = load_labels(path)
    items: list[LabelledItem] = []
    for k, item in enumerate(labels):
        doc = sources[item["source"]]
        scenario = next((s for s in doc["scenarios"] if s["id"] == item["scenario"]), None)
        trial = next(
            (
                t
                for t in doc["trials"]
                if t["scenario_id"] == item["scenario"] and t["trial"] == item.get("trial", 0)
            ),
            None,
        )
        if scenario is None or trial is None:
            raise ValueError(f"labels[{k}]: no trial {item['scenario']}#{item.get('trial', 0)}")
        if not scenario.get("rubric"):
            raise ValueError(f"labels[{k}]: scenario {item['scenario']} has no judge rubric")
        request = JudgeRequest(
            scenario_id=scenario["id"],
            description=scenario.get("description", ""),
            rubric=scenario["rubric"],
            events=trial["transcript"],
        )
        items.append(
            LabelledItem(
                source=item["source"],
                scenario_id=item["scenario"],
                trial=item.get("trial", 0),
                human=item["label"] == "pass",
                verdict=judge.grade(request),
                code_passed=bool(trial["code_passed"]),
                note=item.get("note", ""),
            )
        )
    return AgreementReport(judge.label, items)


def format_agreement(report: AgreementReport) -> str:
    c = report.confusion()
    acc = report.accuracy
    kappa = report.kappa
    lines = [
        f"labelled transcripts: {len(report.items)}"
        f" (judge errors: {len(report.items) - len(report.decided)})",
        f"accuracy: {'n/a' if acc is None else f'{acc:.3f}'}",
        f"cohen's kappa: {'undefined' if kappa is None else f'{kappa:.3f}'}",
        "confusion (rows: judge, cols: human):",
        "              human fail  human pass",
        f"  judge fail  {c['judge_fail_human_fail']:>10}  {c['judge_fail_human_pass']:>10}",
        f"  judge pass  {c['judge_pass_human_fail']:>10}  {c['judge_pass_human_pass']:>10}",
    ]
    code_acc, code_kappa = report.code_accuracy, report.code_kappa
    lines.append(
        "for comparison, code assertions vs the same labels: accuracy "
        f"{'n/a' if code_acc is None else f'{code_acc:.3f}'}, kappa "
        f"{'undefined' if code_kappa is None else f'{code_kappa:.3f}'}"
    )
    wrong = [i for i in report.decided if i.human != i.verdict.passed]
    if wrong:
        lines.append("disagreements:")
        for i in wrong:
            human = "pass" if i.human else "fail"
            lines.append(
                f"  {i.source}/{i.scenario_id}#{i.trial}: human {human}, judge says "
                f"{'pass' if i.verdict.passed else 'fail'} ({i.verdict.reason})"
            )
    return "\n".join(lines)

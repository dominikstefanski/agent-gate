"""Command-line interface.

Exit codes: 0 gate passed (or validation clean), 1 gate failed, 2 bad input (invalid
scenarios, bad flags, an agent that cannot be built) or a gate that could not decide
because a required judge verdict is missing (``--judge-errors error``, the default). CI
can therefore tell "the agent regressed" apart from "the eval itself is broken".
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from agent_gate import __version__
from agent_gate.agents.loader import load_agent
from agent_gate.gate import GateConfig
from agent_gate.judge import make_judge
from agent_gate.judgecheck import (
    format_agreement,
    format_mutation_table,
    run_agreement,
    run_mutation_check,
)
from agent_gate.report.html import write_html
from agent_gate.report.junit import write_junit
from agent_gate.results import write_json
from agent_gate.scenario import Scenario, load_scenarios
from agent_gate.suite import RunResult, TrialResult, run_suite

EXIT_OK, EXIT_GATE_FAILED, EXIT_BAD_INPUT = 0, 1, 2


def _rate(text: str) -> float:
    value = float(text)
    if not 0 <= value <= 1:
        raise argparse.ArgumentTypeError(f"expected a number in [0, 1], got {text}")
    return value


def _confidence(text: str) -> float:
    value = float(text)
    if not 0 < value < 1:
        raise argparse.ArgumentTypeError(f"expected a number strictly between 0 and 1, got {text}")
    return value


def _positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected an integer >= 1, got {text}") from None
    if value < 1:
        raise argparse.ArgumentTypeError(f"expected an integer >= 1, got {text}")
    return value


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("paths", nargs="+", type=Path, help="scenario files or directories")
    p.add_argument(
        "--plugin",
        action="append",
        default=[],
        metavar="MODULE",
        help="import MODULE first (e.g. to register toolsets); repeatable",
    )


def _agent_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--agent", required=True, help="anthropic | openai | package.module:factory")
    p.add_argument("--model", help="model id for anthropic/openai agents")
    p.add_argument("--system-prompt", type=Path, help="file with the agent's system prompt")
    p.add_argument("--seed", type=int, default=0, help="base seed for fault injection")
    p.add_argument(
        "--judge",
        default="none",
        choices=["none", "heuristic", "anthropic"],
        help="judge backend for scenarios with a rubric (default: none)",
    )
    p.add_argument("--judge-model", help="model id for the anthropic judge")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agent-gate", description="Evaluate tool-calling agents and gate releases."
    )
    parser.add_argument("--version", action="version", version=f"agent-gate {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    v = sub.add_parser("validate", help="check scenario files without running anything")
    _common(v)

    r = sub.add_parser("run", help="run scenarios N times and apply the release gate")
    _common(r)
    _agent_args(r)
    r.add_argument(
        "--trials", type=_positive_int, default=5, help="trials per scenario (default 5)"
    )
    r.add_argument(
        "--min-lower-bound",
        type=_rate,
        default=0.5,
        help="per-scenario Wilson lower bound required (default 0.5)",
    )
    r.add_argument(
        "--suite-min-lower-bound",
        type=_rate,
        default=0.8,
        help="pooled Wilson lower bound required (default 0.8)",
    )
    r.add_argument(
        "--confidence", type=_confidence, default=0.95, help="Wilson confidence in (0, 1)"
    )
    r.add_argument(
        "--on-disagreement",
        choices=["fail", "code", "judge"],
        default="fail",
        help="how a code/judge disagreement counts (default: as a failure)",
    )
    r.add_argument(
        "--judge-errors",
        choices=["fail", "error", "ignore"],
        default="error",
        help="trials whose judge produced no verdict: exit 2 (default), count as failures,"
        " or drop them from the statistics",
    )
    r.add_argument("--concurrency", type=_positive_int, default=1, help="trials to run in parallel")
    r.add_argument("--out", type=Path, help="write results.json, report.html and junit.xml here")
    r.add_argument("--quiet", action="store_true", help="only print the gate summary")

    j = sub.add_parser("judge-check", help="measure graders with planted defects and labels")
    _common(j)
    _agent_args(j)
    j.add_argument("--labels", type=Path, help="hand-labelled transcripts for agreement")
    j.add_argument("--json", type=Path, help="write the mutation results as JSON")
    j.add_argument(
        "--max-judge-miss-rate",
        type=_rate,
        help="exit 1 if the judge misses more than this share of mutants",
    )
    j.add_argument(
        "--min-code-catch-rate",
        type=_rate,
        help="exit 1 if code assertions catch less than this share",
    )
    return parser


def _load(paths: Sequence[Path], plugins: Sequence[str]) -> list[Scenario] | None:
    for module in plugins:
        try:
            importlib.import_module(module)
        except ImportError as exc:
            print(f"error: --plugin {module}: {exc}", file=sys.stderr)
            return None
    scenarios, errors = load_scenarios(paths)
    for e in errors:
        print(f"error: {e}", file=sys.stderr)
    if errors:
        print(f"{len(errors)} invalid scenario file(s)", file=sys.stderr)
        return None
    if not scenarios:
        print("error: no scenario files found", file=sys.stderr)
        return None
    return scenarios


def cmd_validate(args: argparse.Namespace) -> int:
    scenarios = _load(args.paths, args.plugin)
    if scenarios is None:
        return EXIT_BAD_INPUT
    print(f"{len(scenarios)} scenario(s) valid")
    return EXIT_OK


def _print_run(run: RunResult, quiet: bool) -> None:
    trials_by: dict[str, list[TrialResult]] = {}
    for t in run.trials:
        trials_by.setdefault(t.scenario_id, []).append(t)
    if not quiet:
        width = max(len(s.scenario_id) for s in run.gate.scenarios)
        for s in run.gate.scenarios:
            mark = "PASS" if s.gate_passed else "FAIL"
            extra = f"  disputed {s.disputed}" if s.disputed else ""
            if s.judge_errors:
                extra += f"  judge errors {s.judge_errors}"
            print(
                f"{mark}  {s.scenario_id.ljust(width)}  {s.passes:>2}/{s.graded:<2}"
                f"  [{s.interval.low:.3f}, {s.interval.high:.3f}]{extra}"
            )
            if s.gate_passed:
                continue
            first_bad = next((t for t in trials_by[s.scenario_id] if t.status != "pass"), None)
            if first_bad is None:
                # Every trial passed, but too few of them to clear the lower bound.
                print(f"      all {s.trials} trials passed; more trials are needed to clear it")
                continue
            for a in first_bad.assertions:
                if not a.passed:
                    print(f"      trial {first_bad.trial}: {a.message}")
            if first_bad.verdict and first_bad.verdict.passed is False:
                print(f"      trial {first_bad.trial}: judge: {first_bad.verdict.reason}")
    g = run.gate
    print(
        f"\nsuite: {g.suite_passes}/{g.suite_graded} trials passed,"
        f" {run.gate_config.confidence:.0%} Wilson interval"
        f" [{g.suite_interval.low:.3f}, {g.suite_interval.high:.3f}]"
    )
    disputed = [t for t in run.trials if t.status == "disputed"]
    if disputed:
        print(f"disagreements between code assertions and judge: {len(disputed)} trial(s)")
        grouped: dict[tuple[str, str], list[TrialResult]] = {}
        for t in disputed:
            grouped.setdefault((t.scenario_id, str(t.disagreement)), []).append(t)
        for (sid, kind), items in grouped.items():
            reason = items[0].verdict.reason if items[0].verdict else ""
            total = len(trials_by[sid])
            print(f"  {sid}: {kind} in {len(items)}/{total} trials (judge: {reason})")
    verdict = "PASSED" if g.passed else "ERROR (no decision)" if g.incomplete else "FAILED"
    print(f"gate: {verdict}")
    for reason in g.reasons:
        print(f"  {reason}")


def cmd_run(args: argparse.Namespace) -> int:
    scenarios = _load(args.paths, args.plugin)
    if scenarios is None:
        return EXIT_BAD_INPUT
    try:
        system = args.system_prompt.read_text(encoding="utf-8") if args.system_prompt else None
        agent = load_agent(args.agent, args.model, system)
        judge = make_judge(args.judge, args.judge_model)
    except (ValueError, ImportError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_BAD_INPUT
    config = GateConfig(
        min_lower_bound=args.min_lower_bound,
        suite_min_lower_bound=args.suite_min_lower_bound,
        confidence=args.confidence,
        on_disagreement=args.on_disagreement,
        judge_errors=args.judge_errors,
    )
    run = run_suite(
        scenarios,
        agent,
        judge=judge,
        trials=args.trials,
        base_seed=args.seed,
        gate_config=config,
        concurrency=args.concurrency,
    )
    _print_run(run, args.quiet)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        doc = write_json(run, args.out / "results.json")
        write_html(doc, args.out / "report.html")
        write_junit(doc, args.out / "junit.xml")
        print(f"reports written to {args.out}/ (results.json, report.html, junit.xml)")
    if run.gate.incomplete:
        print("error: gate could not decide: judge verdicts are missing", file=sys.stderr)
        return EXIT_BAD_INPUT
    return EXIT_OK if run.gate.passed else EXIT_GATE_FAILED


def _mutation_json(report: Any) -> dict[str, Any]:
    return {
        "agent": report.agent_label,
        "judge": report.judge_label,
        "base_total": report.base_total,
        "base_passing": report.base_passing,
        "excluded": report.excluded,
        "judge_false_alarms": report.judge_false_alarms,
        "by_kind": [
            {
                "kind": s.kind,
                "mutants": s.mutants,
                "code_caught": s.code_caught,
                "code_catch_rate": s.code_catch_rate,
                "judge_graded": s.judge_graded,
                "judge_caught": s.judge_caught,
                "judge_errors": s.judge_errors,
                "judge_miss_rate": s.judge_miss_rate,
            }
            for s in report.by_kind()
        ],
        "mutants": [
            {
                "scenario_id": r.mutant.scenario_id,
                "kind": r.mutant.kind,
                "description": r.mutant.description,
                "code_caught": r.code_caught,
                "failed_assertions": r.failed_assertions,
                "judge_verdict": r.verdict.to_json() if r.verdict else None,
                "transcript": r.mutant.episode.events(),
            }
            for r in report.results
        ],
    }


def cmd_judge_check(args: argparse.Namespace) -> int:
    scenarios = _load(args.paths, args.plugin)
    if scenarios is None:
        return EXIT_BAD_INPUT
    try:
        system = args.system_prompt.read_text(encoding="utf-8") if args.system_prompt else None
        agent = load_agent(args.agent, args.model, system)
        judge = make_judge(args.judge, args.judge_model)
    except (ValueError, ImportError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_BAD_INPUT
    if args.labels and judge is None:
        print("error: --labels needs a judge (--judge heuristic or anthropic)", file=sys.stderr)
        return EXIT_BAD_INPUT

    report = run_mutation_check(scenarios, agent, judge, base_seed=args.seed)
    print(f"agent: {report.agent_label}   judge: {report.judge_label or 'none'}")
    print(
        f"base transcripts: {report.base_passing}/{report.base_total} passed their code"
        " assertions and were mutated"
        + (f" (excluded: {', '.join(report.excluded)})" if report.excluded else "")
    )
    if judge is not None:
        print(
            f"judge false alarms on unmutated passing transcripts: "
            f"{len(report.judge_false_alarms)}/{report.judge_baseline_graded}"
            + (f" ({', '.join(report.judge_false_alarms)})" if report.judge_false_alarms else "")
        )
    print()
    print(format_mutation_table(report))
    status = EXIT_OK

    stats = report.by_kind()
    mutants = sum(s.mutants for s in stats)
    caught = sum(s.code_caught for s in stats)
    if args.min_code_catch_rate is not None and mutants:
        rate = caught / mutants
        if rate < args.min_code_catch_rate:
            print(f"\ncode catch rate {rate:.3f} < required {args.min_code_catch_rate}")
            status = EXIT_GATE_FAILED
    decided = sum(s.judge_graded - s.judge_errors for s in stats)
    if args.max_judge_miss_rate is not None and decided:
        missed = decided - sum(s.judge_caught for s in stats)
        if missed / decided > args.max_judge_miss_rate:
            print(f"\njudge miss rate {missed / decided:.3f} > allowed {args.max_judge_miss_rate}")
            status = EXIT_GATE_FAILED

    if args.json:
        args.json.write_text(json.dumps(_mutation_json(report), indent=2) + "\n", encoding="utf-8")
        print(f"\nmutation results written to {args.json}")

    if args.labels and judge is not None:
        try:
            agreement = run_agreement(args.labels, judge)
        except (ValueError, OSError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return EXIT_BAD_INPUT
        print(f"\nagreement with hand labels ({args.labels.name}):")
        print(format_agreement(agreement))
    return status


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    handlers = {"validate": cmd_validate, "run": cmd_run, "judge-check": cmd_judge_check}
    return handlers[args.command](args)


if __name__ == "__main__":
    sys.exit(main())

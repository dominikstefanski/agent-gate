"""Scenario loading and validation.

Validation collects every problem in a file before reporting, and each message carries
the key path (``expect[2].tool_called.args.slot``) so a scenario author can fix the file
in one pass. A second, optional pass checks the scenario against its toolset: unknown
tool names and argument keys are the most common authoring mistakes and otherwise only
show up as confusing assertion failures at run time.
"""

from __future__ import annotations

import difflib
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from agent_gate.matchers import MISSING, MatchMode, validate_expected
from agent_gate.toolset import Fault, Toolset, get_toolset

ID_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]*$")
TOP_LEVEL_KEYS = {
    "id",
    "description",
    "toolset",
    "initial_state",
    "turns",
    "expect",
    "judge",
    "faults",
    "max_steps",
    "tags",
}
EXPECT_KINDS = ("tool_called", "tool_not_called", "tool_order", "final_state")


@dataclass(frozen=True)
class ToolCalled:
    name: str
    args: dict[str, Any] | None = None
    match: MatchMode = "subset"
    turn: int | None = None
    times: int | None = None


@dataclass(frozen=True)
class ToolNotCalled:
    name: str
    args: dict[str, Any] | None = None


@dataclass(frozen=True)
class ToolOrder:
    names: tuple[str, ...]


@dataclass(frozen=True)
class FinalState:
    path: str
    equals: Any = MISSING
    absent: bool = False


Expectation = ToolCalled | ToolNotCalled | ToolOrder | FinalState


@dataclass(frozen=True)
class Scenario:
    id: str
    toolset: str
    turns: tuple[str, ...]
    description: str = ""
    initial_state: dict[str, Any] = field(default_factory=dict)
    expect: tuple[Expectation, ...] = ()
    rubric: str | None = None
    faults: tuple[Fault, ...] = ()
    max_steps: int = 8
    tags: tuple[str, ...] = ()
    source: str | None = None


class ScenarioError(Exception):
    def __init__(self, source: str, errors: list[str]) -> None:
        self.source = source
        self.errors = errors
        lines = "\n".join(f"  - {e}" for e in errors)
        super().__init__(f"{source}: {len(errors)} problem(s)\n{lines}")


def _type_name(value: Any) -> str:
    names: dict[type, str] = {dict: "mapping", list: "list", str: "string"}
    return names.get(type(value), type(value).__name__)


class _Parser:
    def __init__(self) -> None:
        self.errors: list[str] = []

    def err(self, path: str, msg: str) -> None:
        self.errors.append(f"{path}: {msg}")

    def check_keys(self, obj: dict[str, Any], path: str, allowed: Iterable[str]) -> None:
        allowed = set(allowed)
        for key in obj:
            if key not in allowed:
                hint = difflib.get_close_matches(str(key), sorted(allowed), n=1)
                suffix = f" (did you mean {hint[0]!r}?)" if hint else ""
                self.err(f"{path}.{key}" if path else str(key), f"unknown key{suffix}")

    def tool_called(self, body: Any, path: str) -> ToolCalled | None:
        if not isinstance(body, dict):
            self.err(path, f"expected a mapping with 'name', got {_type_name(body)}")
            return None
        self.check_keys(body, path, ("name", "args", "match", "turn", "times"))
        name = body.get("name")
        if not isinstance(name, str) or not name:
            self.err(f"{path}.name", "required, must be a tool name string")
            return None
        args = body.get("args")
        if args is not None:
            if not isinstance(args, dict):
                self.err(f"{path}.args", f"expected a mapping, got {_type_name(args)}")
                args = None
            else:
                self.errors.extend(validate_expected(args, f"{path}.args"))
        mode = body.get("match", "subset")
        if mode not in ("subset", "exact"):
            self.err(f"{path}.match", f"expected 'subset' or 'exact', got {mode!r}")
            mode = "subset"
        turn = body.get("turn")
        if turn is not None and (not isinstance(turn, int) or isinstance(turn, bool) or turn < 1):
            self.err(f"{path}.turn", f"expected a 1-based user turn number, got {turn!r}")
            turn = None
        times = body.get("times")
        if times is not None and (
            not isinstance(times, int) or isinstance(times, bool) or times < 1
        ):
            self.err(f"{path}.times", f"expected a positive integer, got {times!r}")
            times = None
        return ToolCalled(name=name, args=args, match=mode, turn=turn, times=times)

    def tool_not_called(self, body: Any, path: str) -> ToolNotCalled | None:
        if not isinstance(body, dict):
            self.err(path, f"expected a mapping with 'name', got {_type_name(body)}")
            return None
        self.check_keys(body, path, ("name", "args"))
        name = body.get("name")
        if not isinstance(name, str) or not name:
            self.err(f"{path}.name", "required, must be a tool name string")
            return None
        args = body.get("args")
        if args is not None:
            if not isinstance(args, dict):
                self.err(f"{path}.args", f"expected a mapping, got {_type_name(args)}")
                args = None
            else:
                self.errors.extend(validate_expected(args, f"{path}.args"))
        return ToolNotCalled(name=name, args=args)

    def tool_order(self, body: Any, path: str) -> ToolOrder | None:
        if not isinstance(body, list) or len(body) < 2:
            self.err(path, "expected a list of at least two tool names")
            return None
        if not all(isinstance(n, str) and n for n in body):
            self.err(path, "every entry must be a tool name string")
            return None
        return ToolOrder(names=tuple(body))

    def final_state(self, body: Any, path: str) -> FinalState | None:
        if not isinstance(body, dict):
            self.err(path, f"expected a mapping with 'path' and 'equals', got {_type_name(body)}")
            return None
        self.check_keys(body, path, ("path", "equals", "absent"))
        state_path = body.get("path")
        if not isinstance(state_path, str) or not state_path:
            self.err(f"{path}.path", "required, a dotted path such as 'appointments.A1.slot'")
            return None
        has_equals = "equals" in body
        absent = body.get("absent", False)
        if absent not in (True, False):
            self.err(f"{path}.absent", "expected true or false")
            absent = False
        if has_equals == bool(absent):
            self.err(path, "give exactly one of 'equals' or 'absent: true'")
            return None
        if has_equals:
            self.errors.extend(validate_expected(body["equals"], f"{path}.equals"))
            return FinalState(path=state_path, equals=body["equals"])
        return FinalState(path=state_path, absent=True)

    def fault(self, body: Any, path: str) -> Fault | None:
        if not isinstance(body, dict):
            self.err(path, f"expected a mapping, got {_type_name(body)}")
            return None
        self.check_keys(body, path, ("tool", "kind", "on_calls", "probability", "message"))
        tool_name = body.get("tool")
        if not isinstance(tool_name, str) or not tool_name:
            self.err(f"{path}.tool", "required, the tool to fail")
            return None
        kind = body.get("kind", "error")
        if kind not in ("timeout", "error"):
            self.err(f"{path}.kind", f"expected 'timeout' or 'error', got {kind!r}")
            kind = "error"
        on_calls = body.get("on_calls")
        probability = body.get("probability")
        if on_calls is not None and probability is not None:
            self.err(path, "give 'on_calls' or 'probability', not both")
        if on_calls is not None and not (
            isinstance(on_calls, list)
            and on_calls
            and all(isinstance(n, int) and not isinstance(n, bool) and n >= 1 for n in on_calls)
        ):
            self.err(f"{path}.on_calls", "expected a list of 1-based call numbers")
            on_calls = None
        if probability is not None and not (
            isinstance(probability, int | float)
            and not isinstance(probability, bool)
            and 0 < probability <= 1
        ):
            self.err(f"{path}.probability", f"expected a number in (0, 1], got {probability!r}")
            probability = None
        message = body.get("message")
        if message is not None and not isinstance(message, str):
            self.err(f"{path}.message", "expected a string")
            message = None
        return Fault(
            tool=tool_name,
            kind=kind,
            on_calls=tuple(on_calls) if on_calls else None,
            probability=float(probability) if probability is not None else None,
            message=message,
        )

    def scenario(self, data: Any, source: str) -> Scenario | None:
        if not isinstance(data, dict):
            self.err("<root>", f"expected a mapping, got {_type_name(data)}")
            return None
        self.check_keys(data, "", TOP_LEVEL_KEYS)

        sid = data.get("id")
        if not isinstance(sid, str) or not ID_RE.match(sid):
            self.err("id", "required, lowercase letters, digits, '-', '_' or '.'")
        toolset = data.get("toolset")
        if not isinstance(toolset, str) or not toolset:
            self.err("toolset", "required, name of a registered toolset")
        description = data.get("description", "")
        if not isinstance(description, str):
            self.err("description", "expected a string")
            description = ""
        initial_state = data.get("initial_state", {})
        if initial_state is None:
            initial_state = {}
        if not isinstance(initial_state, dict):
            self.err("initial_state", f"expected a mapping, got {_type_name(initial_state)}")
            initial_state = {}

        turns: list[str] = []
        raw_turns = data.get("turns")
        if not isinstance(raw_turns, list) or not raw_turns:
            self.err("turns", "required, a non-empty list of {user: ...} items")
        else:
            for i, t in enumerate(raw_turns):
                p = f"turns[{i}]"
                if not isinstance(t, dict) or set(t) != {"user"}:
                    self.err(p, "each turn must be a mapping with exactly one key, 'user'")
                elif not isinstance(t["user"], str) or not t["user"].strip():
                    self.err(f"{p}.user", "must be a non-empty string")
                else:
                    turns.append(t["user"])

        expectations: list[Expectation] = []
        raw_expect = data.get("expect", [])
        if raw_expect is None:
            raw_expect = []
        if not isinstance(raw_expect, list):
            self.err("expect", f"expected a list, got {_type_name(raw_expect)}")
            raw_expect = []
        for i, item in enumerate(raw_expect):
            p = f"expect[{i}]"
            if not isinstance(item, dict) or len(item) != 1:
                self.err(
                    p, f"each expectation is a mapping with one key: {', '.join(EXPECT_KINDS)}"
                )
                continue
            kind, body = next(iter(item.items()))
            parsed: Expectation | None
            if kind == "tool_called":
                parsed = self.tool_called(body, f"{p}.tool_called")
            elif kind == "tool_not_called":
                parsed = self.tool_not_called(body, f"{p}.tool_not_called")
            elif kind == "tool_order":
                parsed = self.tool_order(body, f"{p}.tool_order")
            elif kind == "final_state":
                parsed = self.final_state(body, f"{p}.final_state")
            else:
                hint = difflib.get_close_matches(str(kind), EXPECT_KINDS, n=1)
                suffix = f" (did you mean {hint[0]!r}?)" if hint else ""
                self.err(p, f"unknown expectation {kind!r}{suffix}")
                parsed = None
            if parsed is not None:
                if (
                    isinstance(parsed, ToolCalled)
                    and parsed.turn
                    and turns
                    and parsed.turn > len(turns)
                ):
                    self.err(f"{p}.tool_called.turn", f"scenario has only {len(turns)} turn(s)")
                expectations.append(parsed)

        rubric: str | None = None
        judge = data.get("judge")
        if judge is not None:
            if not isinstance(judge, dict):
                self.err("judge", "expected a mapping with 'rubric'")
            else:
                self.check_keys(judge, "judge", ("rubric",))
                r = judge.get("rubric")
                if not isinstance(r, str) or not r.strip():
                    self.err("judge.rubric", "required, a non-empty string")
                else:
                    rubric = r.strip()

        if not expectations and rubric is None:
            self.err("<root>", "scenario checks nothing: add 'expect' items or a 'judge' rubric")

        faults: list[Fault] = []
        raw_faults = data.get("faults", []) or []
        if not isinstance(raw_faults, list):
            self.err("faults", "expected a list")
        else:
            for i, f in enumerate(raw_faults):
                parsed_fault = self.fault(f, f"faults[{i}]")
                if parsed_fault:
                    faults.append(parsed_fault)

        max_steps = data.get("max_steps", 8)
        if (
            not isinstance(max_steps, int)
            or isinstance(max_steps, bool)
            or not 1 <= max_steps <= 50
        ):
            self.err("max_steps", "expected an integer between 1 and 50")
            max_steps = 8

        tags = data.get("tags", []) or []
        if not isinstance(tags, list) or not all(isinstance(t, str) for t in tags):
            self.err("tags", "expected a list of strings")
            tags = []

        if self.errors:
            return None
        assert isinstance(sid, str) and isinstance(toolset, str)
        return Scenario(
            id=sid,
            toolset=toolset,
            turns=tuple(turns),
            description=description.strip(),
            initial_state=initial_state,
            expect=tuple(expectations),
            rubric=rubric,
            faults=tuple(faults),
            max_steps=max_steps,
            tags=tuple(tags),
            source=source,
        )


def parse_scenario(data: Any, source: str = "<memory>") -> Scenario:
    parser = _Parser()
    scenario = parser.scenario(data, source)
    if scenario is None:
        raise ScenarioError(source, parser.errors)
    return scenario


def _referenced_tools(s: Scenario) -> list[tuple[str, str, dict[str, Any] | None]]:
    refs: list[tuple[str, str, dict[str, Any] | None]] = []
    for i, e in enumerate(s.expect):
        if isinstance(e, ToolCalled):
            refs.append((f"expect[{i}].tool_called", e.name, e.args))
        elif isinstance(e, ToolNotCalled):
            refs.append((f"expect[{i}].tool_not_called", e.name, e.args))
        elif isinstance(e, ToolOrder):
            refs.extend((f"expect[{i}].tool_order", n, None) for n in e.names)
    refs.extend((f"faults[{i}]", f.tool, None) for i, f in enumerate(s.faults))
    return refs


def check_against_toolset(s: Scenario, toolset_cls: type[Toolset]) -> list[str]:
    """Problems that need the toolset to detect: unknown tools and argument keys."""
    errors: list[str] = []
    names = toolset_cls.tool_names()
    for path, name, args in _referenced_tools(s):
        if name not in names:
            hint = difflib.get_close_matches(name, names, n=1)
            suffix = f" (did you mean {hint[0]!r}?)" if hint else ""
            errors.append(f"{path}: unknown tool {name!r} for toolset {s.toolset!r}{suffix}")
            continue
        schema = toolset_cls.schema_for(name) or {}
        props = schema.get("properties", {})
        for key in args or {}:
            if key not in props:
                hint = difflib.get_close_matches(key, list(props), n=1)
                suffix = f" (did you mean {hint[0]!r}?)" if hint else ""
                errors.append(f"{path}.args.{key}: {name} has no parameter {key!r}{suffix}")
    return errors


def load_scenario_file(path: Path, *, check_toolset: bool = True) -> Scenario:
    source = str(path)
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ScenarioError(source, [f"cannot read file: {exc.strerror or exc}"]) from exc
    except yaml.YAMLError as exc:
        raise ScenarioError(source, [f"invalid YAML: {exc}"]) from exc
    scenario = parse_scenario(data, source)
    if check_toolset:
        try:
            toolset_cls = get_toolset(scenario.toolset)
        except KeyError as exc:
            raise ScenarioError(source, [f"toolset: {exc.args[0]}"]) from exc
        problems = check_against_toolset(scenario, toolset_cls)
        if problems:
            raise ScenarioError(source, problems)
    return scenario


def scenario_files(paths: Iterable[Path]) -> list[Path]:
    files: list[Path] = []
    for p in paths:
        if p.is_dir():
            files.extend(sorted(q for q in p.rglob("*") if q.suffix in (".yaml", ".yml")))
        else:
            files.append(p)
    return files


def load_scenarios(
    paths: Iterable[Path], *, check_toolset: bool = True
) -> tuple[list[Scenario], list[ScenarioError]]:
    """Load every scenario, returning the good ones and all errors (never stopping early)."""
    scenarios: list[Scenario] = []
    errors: list[ScenarioError] = []
    seen: dict[str, str] = {}
    for f in scenario_files(paths):
        try:
            s = load_scenario_file(f, check_toolset=check_toolset)
        except ScenarioError as exc:
            errors.append(exc)
            continue
        if s.id in seen:
            errors.append(
                ScenarioError(str(f), [f"id: duplicate id {s.id!r}, also in {seen[s.id]}"])
            )
            continue
        seen[s.id] = str(f)
        scenarios.append(s)
    return scenarios, errors

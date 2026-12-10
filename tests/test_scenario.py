from pathlib import Path

import pytest

from agent_gate.matchers import MISSING
from agent_gate.scenario import (
    FinalState,
    ScenarioError,
    ToolCalled,
    ToolOrder,
    load_scenario_file,
    load_scenarios,
    parse_scenario,
)
from tests.conftest import make_scenario

SPEC_EXAMPLE = """
id: reschedule-conflict
description: free text
toolset: notes
initial_state: {notes: {a: old}}
turns:
  - user: "I need to move my Tuesday appointment"
  - user: "Thursday at 3 works"
expect:
  - tool_called: {name: write, args: {key: a, value: "2027-01-07T15:00"}}
  - tool_not_called: {name: delete}
  - tool_order: [lookup, write]
  - final_state: {path: "notes.a", equals: "2027-01-07T15:00"}
judge:
  rubric: "Agent must confirm the new time back to the user before ending."
"""


def errors_for(**overrides):
    with pytest.raises(ScenarioError) as info:
        make_scenario(**overrides)
    return info.value.errors


def test_parses_the_documented_schema(tmp_path: Path):
    f = tmp_path / "s.yaml"
    f.write_text(SPEC_EXAMPLE)
    s = load_scenario_file(f)
    assert s.id == "reschedule-conflict"
    assert s.turns == ("I need to move my Tuesday appointment", "Thursday at 3 works")
    assert s.expect[0] == ToolCalled(name="write", args={"key": "a", "value": "2027-01-07T15:00"})
    assert s.expect[2] == ToolOrder(names=("lookup", "write"))
    assert s.expect[3] == FinalState(path="notes.a", equals="2027-01-07T15:00")
    assert s.rubric is not None and s.rubric.startswith("Agent must confirm")


def test_collects_every_problem_with_key_paths():
    errs = errors_for(
        id="Bad Id",
        turns=[{"user": ""}, {"assistant": "hi"}],
        expect=[
            {"tool_caled": {"name": "write"}},
            {"tool_called": {"name": "write", "args": {"slot": {"$regx": "a"}}, "match": "fuzzy"}},
            {"tool_order": ["only-one"]},
            {"final_state": {"path": "notes.a"}},
        ],
    )
    joined = "\n".join(errs)
    assert "id: required, lowercase" in joined
    assert "turns[0].user: must be a non-empty string" in joined
    assert "turns[1]: each turn must be a mapping with exactly one key, 'user'" in joined
    assert "expect[0]: unknown expectation 'tool_caled' (did you mean 'tool_called'?)" in joined
    assert "expect[1].tool_called.args.slot: unknown matcher '$regx'" in joined
    assert "expect[1].tool_called.match: expected 'subset' or 'exact'" in joined
    assert "expect[2].tool_order: expected a list of at least two tool names" in joined
    assert "expect[3].final_state: give exactly one of 'equals' or 'absent: true'" in joined


def test_unknown_top_level_key_gets_a_suggestion():
    errs = errors_for(expectations=[])
    assert any("expectations: unknown key (did you mean 'expect'?)" in e for e in errs)


def test_turn_constraint_must_exist():
    errs = errors_for(expect=[{"tool_called": {"name": "write", "turn": 5}}])
    assert errs == ["expect[0].tool_called.turn: scenario has only 2 turn(s)"]


def test_scenario_must_check_something():
    errs = errors_for(expect=[], judge=None)
    assert any("checks nothing" in e for e in errs)


def test_faults_are_validated():
    errs = errors_for(faults=[{"tool": "lookup", "on_calls": [1], "probability": 0.5}])
    assert "faults[0]: give 'on_calls' or 'probability', not both" in errs
    s = make_scenario(faults=[{"tool": "lookup", "kind": "timeout", "on_calls": [1, 2]}])
    assert s.faults[0].on_calls == (1, 2)


def test_absent_final_state():
    s = make_scenario(expect=[{"final_state": {"path": "notes.b", "absent": True}}])
    assert s.expect[0] == FinalState(path="notes.b", equals=MISSING, absent=True)


def test_toolset_cross_check_catches_typos(tmp_path: Path):
    f = tmp_path / "s.yaml"
    f.write_text(
        SPEC_EXAMPLE.replace("name: write, args: {key: a,", "name: writ, args: {key: a,")
        .replace("[lookup, write]", "[lookup, write]")
        .replace("name: delete", "name: delete, args: {kee: a}")
    )
    with pytest.raises(ScenarioError) as info:
        load_scenario_file(f)
    joined = "\n".join(info.value.errors)
    assert "unknown tool 'writ' for toolset 'notes' (did you mean 'write'?)" in joined
    assert "delete has no parameter 'kee' (did you mean 'key'?)" in joined


def test_unknown_toolset(tmp_path: Path):
    f = tmp_path / "s.yaml"
    f.write_text(SPEC_EXAMPLE.replace("toolset: notes", "toolset: note"))
    with pytest.raises(ScenarioError, match="did you mean 'notes'"):
        load_scenario_file(f)


def test_invalid_yaml_and_duplicates(tmp_path: Path):
    (tmp_path / "a.yaml").write_text(SPEC_EXAMPLE)
    (tmp_path / "b.yaml").write_text(SPEC_EXAMPLE)
    (tmp_path / "c.yaml").write_text("id: [unclosed")
    good, errors = load_scenarios([tmp_path])
    assert [s.id for s in good] == ["reschedule-conflict"]
    messages = "\n".join(str(e) for e in errors)
    assert "duplicate id 'reschedule-conflict'" in messages
    assert "invalid YAML" in messages


def test_parse_rejects_non_mapping():
    with pytest.raises(ScenarioError, match="expected a mapping"):
        parse_scenario(["not", "a", "mapping"])

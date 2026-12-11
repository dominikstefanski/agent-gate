import json
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from agent_gate.cli import EXIT_BAD_INPUT, EXIT_GATE_FAILED, EXIT_OK, main
from agent_gate.judge import Verdict

ROOT = Path(__file__).parent.parent
SCENARIOS = ROOT / "examples" / "bike_shop" / "scenarios"
SCHEMA = json.loads((ROOT / "schema" / "results.schema.json").read_text())


def strict(schema):
    """The published schema with unknown fields forbidden on every object it describes.

    The published schema accepts additional properties because 1.x may add fields; this
    copy checks that everything agent-gate itself writes is listed in the schema.
    """
    if isinstance(schema, dict):
        out = {k: strict(v) for k, v in schema.items()}
        if out.get("type") == "object" and "properties" in out:
            out["additionalProperties"] = False
        return out
    if isinstance(schema, list):
        return [strict(v) for v in schema]
    return schema


STRICT_SCHEMA = strict(SCHEMA)


def run_cli(*args):
    return main([str(a) for a in args])


def test_validate_ok_and_invalid(tmp_path, capsys):
    assert run_cli("validate", SCENARIOS) == EXIT_OK
    assert "25 scenario(s) valid" in capsys.readouterr().out
    bad = tmp_path / "bad.yaml"
    bad.write_text(
        "id: x\ntoolset: bike_shop\nturns: [{user: hi}]\nexpect: [{tool_called: {name: bok}}]\n"
    )
    assert run_cli("validate", bad) == EXIT_BAD_INPUT
    err = capsys.readouterr().err
    assert "unknown tool 'bok'" in err


def test_run_exit_codes_follow_the_gate(tmp_path):
    common = ["run", SCENARIOS, "--trials", "3", "--min-lower-bound", "0.2", "--quiet"]
    assert run_cli(*common, "--agent", "agent_gate_demo.agent:v1") == EXIT_OK
    assert run_cli(*common, "--agent", "agent_gate_demo.agent:v2") == EXIT_GATE_FAILED
    assert run_cli(*common, "--agent", "agent_gate_demo.agent:v3") == EXIT_GATE_FAILED


def test_missing_file_and_unimportable_plugin_are_bad_input(tmp_path, capsys):
    assert run_cli("validate", tmp_path / "missing.yaml") == EXIT_BAD_INPUT
    assert "missing.yaml" in capsys.readouterr().err
    assert run_cli("validate", SCENARIOS, "--plugin", "no_such_module") == EXIT_BAD_INPUT
    assert "--plugin no_such_module" in capsys.readouterr().err


def test_run_reports_a_scenario_that_passed_every_trial_but_too_few(capsys):
    # 3/3 has a Wilson lower bound of 0.439, under the default 0.5, so the gate fails
    # with no failing trial to show.
    code = run_cli(
        "run", SCENARIOS / "quote-only.yaml", "--agent", "agent_gate_demo.agent:v1", "--trials", 3
    )
    assert code == EXIT_GATE_FAILED
    out = capsys.readouterr().out
    assert "FAIL  quote-only" in out
    assert "all 3 trials passed; more trials are needed to clear it" in out


def test_run_rejects_bad_agent_spec(capsys):
    assert run_cli("run", SCENARIOS, "--agent", "nope") == EXIT_BAD_INPUT
    assert run_cli("run", SCENARIOS, "--agent", "agent_gate_demo.agent:missing") == EXIT_BAD_INPUT
    assert run_cli("run", SCENARIOS, "--agent", "openai") == EXIT_BAD_INPUT  # no model given
    assert "needs --model" in capsys.readouterr().err


@pytest.mark.parametrize(
    "flags",
    [
        ["--trials", "0"],
        ["--trials", "x"],
        ["--concurrency", "0"],
        ["--confidence", "1.5"],
        ["--confidence", "1"],
        ["--confidence", "0"],
        ["--min-lower-bound", "-0.1"],
        ["--min-lower-bound", "1.1"],
        ["--suite-min-lower-bound", "2"],
    ],
)
def test_numeric_flags_are_validated_at_parse_time(flags, capsys):
    with pytest.raises(SystemExit) as exc:
        run_cli("run", SCENARIOS, "--agent", "agent_gate_demo.agent:v1", *flags)
    assert exc.value.code == EXIT_BAD_INPUT
    assert "expected" in capsys.readouterr().err


class BrokenJudge:
    label = "broken"

    def grade(self, request):
        return Verdict(None, "", error="outage")


def run_with_broken_judge(monkeypatch, tmp_path, *extra):
    monkeypatch.setattr("agent_gate.cli.make_judge", lambda name, model=None: BrokenJudge())
    out = tmp_path / "out"
    code = run_cli(
        "run",
        SCENARIOS,
        "--agent",
        "agent_gate_demo.agent:v1",
        "--trials",
        "3",
        "--judge",
        "heuristic",
        "--quiet",
        "--out",
        out,
        *extra,
    )
    return code, json.loads((out / "results.json").read_text())


def test_judge_errors_default_is_an_infra_error_not_a_gate_failure(monkeypatch, tmp_path, capsys):
    code, doc = run_with_broken_judge(monkeypatch, tmp_path)
    assert code == EXIT_BAD_INPUT
    assert "judge verdicts are missing" in capsys.readouterr().err
    assert doc["gate"]["incomplete"] is True
    assert doc["gate"]["passed"] is False
    assert doc["config"]["gate"]["judge_errors"] == "error"
    Draft202012Validator(STRICT_SCHEMA).validate(doc)


def test_judge_errors_ignore_gates_on_the_rest(monkeypatch, tmp_path):
    # Every rubric scenario is unconfirmed and dropped; the rest pass on code assertions.
    code, doc = run_with_broken_judge(monkeypatch, tmp_path, "--judge-errors", "ignore")
    errored = [s for s in doc["scenarios"] if s["summary"]["judge_errors"]]
    assert errored
    assert all(s["summary"]["graded"] == 0 for s in errored)
    assert doc["gate"]["incomplete"] is False
    Draft202012Validator(STRICT_SCHEMA).validate(doc)
    errored_trials = [t for t in doc["trials"] if t["status"] == "judge_error"]
    assert errored_trials and all(t["counts_as_pass"] is None for t in errored_trials)
    assert code == EXIT_GATE_FAILED  # scenarios with nothing graded cannot pass


def test_reports_count_passes_out_of_graded_trials(monkeypatch, tmp_path):
    # With judge errors ignored, a rubric scenario has 3 trials and 0 graded. The reports
    # must say 0/0, as the terminal summary does, not 0/3 as if the trials had failed.
    run_with_broken_judge(monkeypatch, tmp_path, "--judge-errors", "ignore")
    html = (tmp_path / "out" / "report.html").read_text()
    assert "<span class='meta'>0/0</span>" in html
    assert "<span class='meta'>0/3</span>" not in html
    junit = ET.parse(tmp_path / "out" / "junit.xml").getroot()
    messages = [f.get("message", "") for f in junit.iter("failure")]
    assert messages and all(m.startswith("0/0 passed") for m in messages)
    assert "cites #None" not in (tmp_path / "out" / "junit.xml").read_text()


def test_judge_errors_fail_counts_them_as_failures(monkeypatch, tmp_path):
    code, doc = run_with_broken_judge(monkeypatch, tmp_path, "--judge-errors", "fail")
    assert code == EXIT_GATE_FAILED
    errored = [s for s in doc["scenarios"] if s["summary"]["judge_errors"]]
    assert all(s["summary"]["graded"] == s["summary"]["trials"] for s in errored)
    assert all(s["summary"]["passes"] == 0 for s in errored)
    errored_trials = [t for t in doc["trials"] if t["status"] == "judge_error"]
    assert errored_trials and all(t["counts_as_pass"] is False for t in errored_trials)


@pytest.fixture(scope="module")
def v3_reports(tmp_path_factory):
    out = tmp_path_factory.mktemp("v3")
    code = main(
        [
            "run",
            str(SCENARIOS),
            "--agent",
            "agent_gate_demo.agent:v3",
            "--trials",
            "2",
            "--min-lower-bound",
            "0.3",
            "--judge",
            "heuristic",
            "--out",
            str(out),
            "--quiet",
        ]
    )
    assert code == EXIT_GATE_FAILED
    return out


def test_results_json_matches_schema(v3_reports):
    doc = json.loads((v3_reports / "results.json").read_text())
    errors = sorted(
        Draft202012Validator(STRICT_SCHEMA).iter_errors(doc), key=lambda e: list(e.path)
    )
    assert errors == [], [f"{list(e.path)}: {e.message}" for e in errors[:5]]
    assert doc["agent"]["label"] == "bike-shop-reference-v3"
    assert len(doc["trials"]) == 50
    t = next(t for t in doc["trials"] if t["scenario_id"] == "book-brake-happy")
    assert t["status"] == "disputed" and t["disagreement"] == "code_fail_judge_pass"
    assert any("in turn(s) [2]" in a["message"] for a in t["assertions"] if not a["passed"])
    assert t["tool_calls"][-1]["name"] == "book_appointment"


def test_strict_schema_catches_unlisted_fields(v3_reports):
    doc = json.loads((v3_reports / "results.json").read_text())
    doc["trials"][0]["unexpected"] = 1
    assert list(Draft202012Validator(STRICT_SCHEMA).iter_errors(doc))


def test_published_schema_accepts_unknown_fields(v3_reports):
    # Additive 1.x fields must not break a consumer that validates with the schema.
    doc = json.loads((v3_reports / "results.json").read_text())
    trial = doc["trials"][0]
    doc["future_field"] = {"x": 1}
    doc["gate"]["suite"]["future_field"] = 1
    doc["scenarios"][0]["summary"]["future_field"] = 1
    trial["future_field"] = "y"
    trial["tool_calls"][0]["future_field"] = True
    trial["assertions"][0]["future_field"] = None
    trial["transcript"][0]["future_field"] = []
    Draft202012Validator(SCHEMA).validate(doc)


def test_counts_as_pass_and_call_index_in_results(v3_reports):
    doc = json.loads((v3_reports / "results.json").read_text())
    policy = doc["config"]["gate"]["on_disagreement"]
    assert policy == "fail"
    for t in doc["trials"]:
        assert t["counts_as_pass"] is (t["status"] == "pass")
        n = len(t["tool_calls"])
        for a in t["assertions"]:
            assert a["call_index"] is None or 0 <= a["call_index"] < n
    for s in doc["scenarios"]:
        trials = [t for t in doc["trials"] if t["scenario_id"] == s["id"]]
        assert s["summary"]["passes"] == sum(t["counts_as_pass"] is True for t in trials)
    t = next(t for t in doc["trials"] if t["scenario_id"] == "book-brake-happy")
    [wrong_turn] = [a for a in t["assertions"] if "in turn(s) [2]" in a["message"]]
    assert t["tool_calls"][wrong_turn["call_index"]]["turn"] == 2


def test_junit_has_one_case_per_scenario_with_failures(v3_reports):
    root = ET.parse(v3_reports / "junit.xml").getroot()
    cases = root.findall(".//testcase")
    assert len(cases) == 25
    failed = [c.get("name") for c in cases if c.find("failure") is not None]
    assert "book-brake-happy" in failed and "cancel-happy" not in failed
    assert root.get("failures") == str(len(failed))


def test_html_report_is_self_contained_and_escaped(v3_reports):
    html = (v3_reports / "report.html").read_text()
    assert html.startswith("<!DOCTYPE html>")
    assert "gate fail" in html
    assert "<script" not in html and "http" not in html.split("</style>")[1]
    assert "code and judge disagree" in html
    assert "You&#x27;re booked" in html  # transcript text is escaped


def test_judge_check_with_thresholds_and_labels(tmp_path, capsys):
    out = tmp_path / "mut.json"
    code = run_cli(
        "judge-check",
        SCENARIOS,
        "--agent",
        "agent_gate_demo.agent:v1",
        "--judge",
        "heuristic",
        "--json",
        out,
        "--max-judge-miss-rate",
        "0.5",
    )
    assert code == EXIT_GATE_FAILED  # the heuristic judge misses most planted defects
    text = capsys.readouterr().out
    assert "judge miss rate" in text and "remove_confirmation" in text
    doc = json.loads(out.read_text())
    assert {k["kind"] for k in doc["by_kind"]} >= {"drop_required_call", "fabricate_success"}
    assert (
        run_cli(
            "judge-check",
            SCENARIOS,
            "--agent",
            "agent_gate_demo.agent:v1",
            "--min-code-catch-rate",
            "0.5",
        )
        == EXIT_OK
    )
    assert (
        run_cli(
            "judge-check",
            SCENARIOS,
            "--agent",
            "agent_gate_demo.agent:v1",
            "--labels",
            tmp_path / "x.yaml",
        )
        == EXIT_BAD_INPUT
    )  # labels need a judge

"""JUnit XML so CI systems can show one test case per scenario."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any


def _trial_lines(trial: dict[str, Any]) -> list[str]:
    lines = [f"trial {trial['trial']} (seed {trial['seed']}): {trial['status']}"]
    if trial["disagreement"]:
        lines.append(f"  disagreement: {trial['disagreement']}")
    if trial["error"]:
        lines.append(f"  agent error: {trial['error']}")
    lines.extend(f"  - {a['message']}" for a in trial["assertions"] if not a["passed"])
    v = trial["judge_verdict"]
    if v is not None:
        verdict = {True: "pass", False: "fail", None: "error"}[v["passed"]]
        detail = v["error"] or v["reason"]
        cites = f" (cites #{v['cited_turn']})" if v["cited_turn"] is not None else ""
        lines.append(f"  judge: {verdict}{cites}: {detail}")
    return lines


def junit_xml(doc: dict[str, Any]) -> str:
    agent = doc["agent"]["label"]
    by_scenario: dict[str, list[dict[str, Any]]] = {}
    for t in doc["trials"]:
        by_scenario.setdefault(t["scenario_id"], []).append(t)
    failures = sum(not s["summary"]["gate_passed"] for s in doc["scenarios"])

    root = ET.Element(
        "testsuites", name="agent-gate", tests=str(len(doc["scenarios"])), failures=str(failures)
    )
    suite = ET.SubElement(
        root,
        "testsuite",
        name=f"agent-gate[{agent}]",
        tests=str(len(doc["scenarios"])),
        failures=str(failures),
        errors="0",
        timestamp=doc["started_at"],
    )
    props = ET.SubElement(suite, "properties")
    for key, value in (
        ("run_id", doc["run_id"]),
        ("judge", (doc["judge"] or {}).get("label", "none")),
        ("gate_passed", str(doc["gate"]["passed"]).lower()),
        ("trials_per_scenario", str(doc["config"]["trials_per_scenario"])),
    ):
        ET.SubElement(props, "property", name=key, value=value)

    for s in doc["scenarios"]:
        sm = s["summary"]
        case = ET.SubElement(suite, "testcase", classname=f"agent-gate.{agent}", name=s["id"])
        headline = (
            f"{sm['passes']}/{sm['graded']} passed, Wilson lower bound {sm['ci_low']:.3f}"
            f" (min {doc['config']['gate']['min_lower_bound']})"
        )
        details = [line for t in by_scenario.get(s["id"], []) for line in _trial_lines(t)]
        if not sm["gate_passed"]:
            failure = ET.SubElement(case, "failure", message=headline, type="GateFailure")
            failure.text = "\n".join(details)
        out = ET.SubElement(case, "system-out")
        out.text = headline + "\n" + "\n".join(details)
    ET.indent(root)
    return ET.tostring(root, encoding="unicode", xml_declaration=True) + "\n"


def write_junit(doc: dict[str, Any], path: Path) -> None:
    path.write_text(junit_xml(doc), encoding="utf-8")

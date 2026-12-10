"""Single-file HTML report. No scripts and no external assets, so it can be attached to a
CI run or emailed and still open anywhere."""

from __future__ import annotations

import json
from html import escape
from pathlib import Path
from typing import Any

CSS = """
:root { --fg:#1d1f23; --muted:#5f6670; --line:#d9dce1; --bg:#ffffff; --soft:#f4f5f7;
        --pass:#1f7a3f; --fail:#b42318; --warn:#9a5b00; --mono: ui-monospace, Menlo, monospace; }
* { box-sizing: border-box; }
body { font: 15px/1.5 system-ui, -apple-system, Segoe UI, sans-serif; color: var(--fg);
       background: var(--bg); margin: 0 auto; max-width: 1100px; padding: 32px 24px 64px; }
h1 { font-size: 22px; margin: 0 0 4px; }
h2 { font-size: 17px; margin: 32px 0 8px; }
.meta { color: var(--muted); font-size: 13px; }
.verdict { display: inline-block; font-weight: 600; padding: 2px 10px; border-radius: 4px;
           color: #fff; margin-right: 8px; }
.verdict.pass { background: var(--pass); } .verdict.fail { background: var(--fail); }
table { border-collapse: collapse; width: 100%; font-size: 14px; }
th, td { text-align: left; padding: 6px 8px; border-bottom: 1px solid var(--line);
         vertical-align: top; }
th { font-weight: 600; color: var(--muted); font-size: 12px; text-transform: uppercase; }
td.num { font-variant-numeric: tabular-nums; white-space: nowrap; }
.status-pass { color: var(--pass); font-weight: 600; }
.status-fail { color: var(--fail); font-weight: 600; }
.status-disputed, .status-judge_error { color: var(--warn); font-weight: 600; }
.ci { position: relative; width: 160px; height: 10px; background: var(--soft);
      border-radius: 2px; display: inline-block; vertical-align: middle; }
.ci .band { position: absolute; top: 0; bottom: 0; background: #8aa4c8; border-radius: 2px; }
.ci .point { position: absolute; top: -2px; width: 2px; height: 14px; background: var(--fg); }
.ci .min { position: absolute; top: -3px; width: 0; height: 16px;
           border-left: 2px dashed var(--fail); }
details { border: 1px solid var(--line); border-radius: 6px; margin: 8px 0; }
summary { cursor: pointer; padding: 8px 12px; }
details > div { padding: 0 12px 12px; }
.trial { border-top: 1px solid var(--line); padding-top: 10px; margin-top: 10px; }
.ev { font-family: var(--mono); font-size: 12.5px; white-space: pre-wrap; margin: 2px 0;
      padding: 3px 8px; border-left: 3px solid var(--line); }
.ev.user { border-color: #6b7a90; } .ev.assistant { border-color: #2f6fd0; }
.ev.tool_result { border-color: #9aa3ad; color: var(--muted); }
.ev.err { border-color: var(--fail); color: var(--fail); }
.ev.cited { background: #fff6d6; }
ul.fails { margin: 6px 0; padding-left: 18px; color: var(--fail); }
pre.state { font-family: var(--mono); font-size: 12px; background: var(--soft); padding: 8px;
            overflow-x: auto; }
"""


def _ci_bar(low: float, high: float, rate: float, minimum: float) -> str:
    return (
        f'<span class="ci" title="Wilson interval {low:.3f} to {high:.3f}; gate minimum '
        f'{minimum}"><span class="band" style="left:{low * 100:.1f}%;width:'
        f'{max(0.5, (high - low) * 100):.1f}%"></span><span class="point" style="left:'
        f'{rate * 100:.1f}%"></span><span class="min" style="left:{minimum * 100:.1f}%">'
        "</span></span>"
    )


def _event(e: dict[str, Any], cited: int | None) -> str:
    classes = ["ev", e["type"]]
    if e.get("is_error"):
        classes.append("err")
    if cited is not None and e["index"] == cited:
        classes.append("cited")
    if e["type"] == "user":
        body = f"USER: {e['text']}"
    elif e["type"] == "assistant":
        parts = [f"ASSISTANT: {e['text']}"] if e["text"] else []
        parts += [
            f"CALL {c['name']}({json.dumps(c['args'], sort_keys=True)})" for c in e["tool_calls"]
        ]
        body = "\n".join(parts) or "ASSISTANT: <empty>"
    elif e["type"] == "tool_result":
        status = "ERROR" if e["is_error"] else "OK"
        body = f"RESULT {e['name']} {status}: {json.dumps(e['output'], sort_keys=True)}"
    else:
        body = f"NOTE: {e['text']}"
    return f'<div class="{" ".join(classes)}">[{e["index"]}] {escape(body)}</div>'


def _trial(t: dict[str, Any]) -> str:
    v = t["judge_verdict"]
    cited = v["cited_turn"] if v else None
    out = [
        '<div class="trial">',
        f'<div><b>trial {t["trial"]}</b> <span class="status-{t["status"]}">{t["status"]}</span>'
        f' <span class="meta">seed {t["seed"]}</span></div>',
    ]
    if t["disagreement"]:
        out.append(
            f'<div class="status-disputed">code and judge disagree: {t["disagreement"]}</div>'
        )
    if t["error"]:
        out.append(f'<div class="status-fail">agent error: {escape(t["error"])}</div>')
    fails = [a for a in t["assertions"] if not a["passed"]]
    if fails:
        out.append(
            '<ul class="fails">'
            + "".join(f"<li>{escape(a['message'])}</li>" for a in fails)
            + "</ul>"
        )
    if v:
        verdict = {True: "pass", False: "fail", None: "error"}[v["passed"]]
        out.append(
            f"<div>judge <b>{verdict}</b>: {escape(v['error'] or v['reason'])}"
            + (f" (cites [{cited}])" if cited is not None else "")
            + "</div>"
        )
    out.extend(_event(e, cited) for e in t["transcript"])
    out.append(
        "<details><summary>final state</summary><div>"
        f'<pre class="state">{escape(json.dumps(t["final_state"], indent=2, sort_keys=True))}</pre>'
        "</div></details>"
    )
    out.append("</div>")
    return "\n".join(out)


def render_html(doc: dict[str, Any]) -> str:
    gate = doc["gate"]
    suite = gate["suite"]
    minimum = doc["config"]["gate"]["min_lower_bound"]
    verdict = "pass" if gate["passed"] else "fail"
    judge = (doc["judge"] or {}).get("label", "none")
    trials_by: dict[str, list[dict[str, Any]]] = {}
    for t in doc["trials"]:
        trials_by.setdefault(t["scenario_id"], []).append(t)

    rows = []
    for s in doc["scenarios"]:
        sm = s["summary"]
        status = "pass" if sm["gate_passed"] else "fail"
        rows.append(
            f"<tr><td><a href='#s-{escape(s['id'])}'>{escape(s['id'])}</a></td>"
            f"<td class='num'>{sm['passes']}/{sm['trials']}</td>"
            f"<td class='num'>{sm['ci_low']:.3f} to {sm['ci_high']:.3f}</td>"
            f"<td>{_ci_bar(sm['ci_low'], sm['ci_high'], sm['pass_rate'], minimum)}</td>"
            f"<td class='num'>{sm['disputed'] or ''}</td>"
            f"<td class='status-{status}'>{status}</td></tr>"
        )

    sections = []
    for s in doc["scenarios"]:
        sm = s["summary"]
        status = "pass" if sm["gate_passed"] else "fail"
        trials = trials_by.get(s["id"], [])
        rubric = f"<p><b>Rubric:</b> {escape(s['rubric'])}</p>" if s["rubric"] else ""
        sections.append(
            f"<details id='s-{escape(s['id'])}'><summary><span class='status-{status}'>{status}"
            f"</span> {escape(s['id'])} <span class='meta'>{sm['passes']}/{sm['trials']}</span>"
            f"</summary><div><p>{escape(s['description'])}</p>{rubric}"
            + "".join(_trial(t) for t in trials)
            + "</div></details>"
        )

    reasons = "".join(f"<li>{escape(r)}</li>" for r in gate["reasons"])
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>agent-gate: {escape(doc["agent"]["label"])}</title>
<style>{CSS}</style></head><body>
<h1><span class="verdict {verdict}">gate {verdict}</span>{escape(doc["agent"]["label"])}</h1>
<div class="meta">run {escape(doc["run_id"])} · {escape(doc["started_at"])} · judge
{escape(judge)} · {doc["config"]["trials_per_scenario"]} trials per scenario</div>
<p>Suite: {suite["passes"]}/{suite["trials"]} trials passed, Wilson interval
{suite["ci_low"]:.3f} to {suite["ci_high"]:.3f} (gate needs lower bound
&ge; {doc["config"]["gate"]["suite_min_lower_bound"]} for the suite and &ge; {minimum}
per scenario).</p>
{"<ul class='fails'>" + reasons + "</ul>" if reasons else ""}
<h2>Scenarios</h2>
<table><thead><tr><th>scenario</th><th>passed</th>
<th>{doc["config"]["gate"]["confidence"]:.0%} interval</th><th></th>
<th>disputed</th><th>gate</th></tr></thead><tbody>
{"".join(rows)}
</tbody></table>
<h2>Trials</h2>
{"".join(sections)}
</body></html>
"""


def write_html(doc: dict[str, Any], path: Path) -> None:
    path.write_text(render_html(doc), encoding="utf-8")

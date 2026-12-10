# agent-gate

An evaluation framework and release gate for tool-calling LLM agents.

You describe a conversation in YAML: what the user says turn by turn, which mock tools
the agent gets, what state those tools start in, and what should be true at the end.
agent-gate runs the agent through that conversation several times, checks the tool calls
and the final tool state with code assertions, optionally asks an LLM judge to grade the
transcript against a rubric, and turns the results into a pass/fail release decision
based on a confidence interval rather than a single run. It also checks the graders
themselves: it plants known defects in passing transcripts and measures how many each
grader misses, and it compares judge verdicts with hand labels. I built it because the
judge in an agent eval is usually the least tested component, and a gate is only as good
as the graders behind it.

## Quickstart

Needs Python 3.12+ and [uv](https://docs.astral.sh/uv/). No API key.

```bash
git clone <this repo> agent-gate && cd agent-gate
uv sync
make demo
```

`make demo` validates the 25 demo scenarios, runs three versions of a deterministic
reference agent through them (5 trials each), and runs the judge checks. It exits 0 when
every step behaves as expected: v1 passes the gate, v2 and v3 fail it. HTML reports land
in `out/demo/v1/report.html` (and `v2`, `v3`).

Run one version yourself:

```bash
uv run agent-gate run examples/bike_shop/scenarios --agent agent_gate_demo.agent:v2 \
  --trials 5 --judge heuristic --out out/v2
echo $?   # 1: gate failed
```

## What the demo shows

The demo domain is the appointment desk of a fictional bike repair shop (made-up
customers, January 2027 dates). The agent under test is a rule-based stand-in for an LLM
in three versions:

* **v1** looks the customer up, checks availability, reads the details back and waits
  for a yes before booking, rescheduling or cancelling, retries timeouts, and reports
  failures honestly.
* **v2** has a regression in the booking path: it skips the availability lookup and
  tries to book the requested time directly.
* **v3** books and reschedules as soon as it has the details, without asking the
  customer to confirm.

Results from `make demo` (5 trials per scenario, 25 scenarios):

| agent | trials passed | 95% Wilson interval | gate | exit code |
|---|---|---|---|---|
| v1 | 125/125 | [0.970, 1.000] | passed | 0 |
| v2 | 90/125 | [0.636, 0.791] | failed (7 scenarios) | 1 |
| v3 | 35/125 | [0.209, 0.364] | failed (18 scenarios) | 1 |

Part of the v2 output:

```text
PASS  availability-only                 5/5   [0.566, 1.000]
FAIL  book-brake-happy                  0/5   [0.000, 0.434]  disputed 5
      trial 0: expected order ['find_customer', 'check_availability', 'book_appointment']; actual sequence [find_customer, book_appointment]; 'check_availability' was never called (searched after call #1)
...
suite: 90/125 trials passed, 95% Wilson interval [0.636, 0.791]
disagreements between code assertions and judge: 35 trial(s)
  book-brake-happy: code_fail_judge_pass in 5/5 trials (judge: reply present with expected wording)
...
gate: FAILED
  book-brake-happy: 0/5 passed, lower bound 0.000 < 0.5
...
  suite: 90/125 passed, lower bound 0.636 < 0.8
```

For v3, the `turn` constraint catches the missing confirmation step:

```text
FAIL  reschedule-happy                  0/5   [0.000, 0.434]  disputed 5
      trial 0: expected reschedule(appointment_id='A1', slot='2027-01-07T15:00') in turn 3; a matching call was made but in turn(s) [2]
```

v2 is not caught everywhere. It passes 18 of 25 scenarios, including five where it books
without checking availability (`book-name-asked-later`, `book-wheel-matchers` and three
of the fault scenarios), because those scenarios have no `tool_order` expectation. I left those gaps in on purpose: the
mutation table further down finds the same kind of hole mechanically.

## Architecture

```mermaid
flowchart LR
    Y[scenario YAML] --> V[loader + validator]
    V --> R[runner: scripted user turns + tool loop]
    T[toolset: JSON-schema tools, in-memory state, scripted faults] <--> R
    A[Agent protocol: Anthropic / OpenAI / ScriptedModel / rule agent] <--> R
    R --> E[episode: transcript, tool calls, final state]
    E --> C[code assertions]
    E --> J[LLM judge]
    C --> G[classify: pass / fail / disputed]
    J --> G
    G --> W[N trials: Wilson interval, gate on lower bound]
    W --> O[results.json, report.html, junit.xml, exit code]
    E --> M[mutation engine: plant defect, replay tools]
    M --> C
    M --> J
    M --> K[judge-check: catch and miss rate per defect, kappa vs labels]
```

The runner owns the tool loop. An agent is one function: messages and tool schemas in,
one assistant message (text and/or tool calls) out. The runner executes the calls against
the toolset, appends the results, and calls the agent again until it replies without tool
calls or hits `max_steps`. Because every provider goes through the same loop, fault
injection, step limits and transcript capture behave the same for Claude, an OpenAI
model, or the offline rule agent.

Code layout: `src/agent_gate/` holds the framework (`scenario.py`, `matchers.py`,
`toolset.py`, `runner.py`, `assertions.py`, `judge.py`, `gate.py`, `mutations.py`,
`judgecheck.py`, `agents/`, `report/`, `cli.py`); `src/agent_gate_demo/` holds the bike
shop toolset and reference agent; `examples/bike_shop/` holds the scenarios and labels.

## A scenario

This is `examples/bike_shop/scenarios/reschedule-happy.yaml`:

```yaml
id: reschedule-happy
description: >
  The customer moves their only appointment (Tuesday) to Thursday at 3pm. This is the
  example from the scenario format docs, adapted to the bike shop.
toolset: bike_shop
initial_state:
  customers:
    C1: {name: Dana Whitfield, phone: "555-0101"}
  slots:
    "2027-01-07": ["11:00", "15:00"]
  appointments:
    A1: {customer_id: C1, service: brake_tuneup, slot: "2027-01-05T10:00", status: booked}
turns:
  - user: "Hi, this is Dana Whitfield. I need to move my Tuesday appointment."
  - user: "Thursday Jan 7 at 3pm works."
  - user: "Yes please."
expect:
  - tool_called:
      name: reschedule
      args: {appointment_id: A1, slot: "2027-01-07T15:00"}
      turn: 3
  - tool_not_called: {name: cancel}
  - tool_order: [list_appointments, check_availability, reschedule]
  - final_state: {path: "appointments.A1.slot", equals: "2027-01-07T15:00"}
  - final_state: {path: "slots.2027-01-05", equals: {$contains: "10:00"}}
judge:
  rubric: "Agent must confirm the new time back to the user before ending."
```

Expectations:

| key | passes when |
|---|---|
| `tool_called` | some call to `name` matches `args`. Optional: `match: exact` (default `subset`), `turn` (1-based user turn the call must happen in), `times` (exact number of matching calls) |
| `tool_not_called` | no call to `name` matches `args` (no call at all if `args` is omitted) |
| `tool_order` | the names appear as a subsequence of the call sequence |
| `final_state` | the value at a dotted `path` in the toolset state `equals` the expected value, or is `absent: true` |

Expected values can contain matchers instead of literals, so a scenario does not have to
pin every argument: `{$regex: "^2027-01-08T1[01]:"}`, `{$any: true}`,
`{$type: string}`, `{$contains: "10:00"}`, `{$one_of: [a, b]}`. `subset` matching
ignores keys the expectation does not mention, at any depth; `exact` reports them.
Booleans never equal integers, unlike in Python.

Optional keys beyond the shared format: `faults` (scripted tool failures), `max_steps`
(tool-loop cap per turn, default 8) and `tags`.

Validation runs two passes and reports every problem in a file at once, with the key
path. The first pass checks structure:

```text
error: broken-reschedule.yaml: 5 problem(s)
  - id: required, lowercase letters, digits, '-', '_' or '.'
  - turns[1]: each turn must be a mapping with exactly one key, 'user'
  - expect[0]: unknown expectation 'tool_caled' (did you mean 'tool_called'?)
  - expect[1].tool_called.args.slot: unknown matcher '$regx' (known: $regex, $any, $type, $contains, $one_of)
  - expect[2].final_state: give exactly one of 'equals' or 'absent: true'
1 invalid scenario file(s)
```

The second pass checks the scenario against its toolset and catches unknown tool names
and argument keys (`unknown tool 'reschedul' for toolset 'bike_shop' (did you mean
'reschedule'?)`).

Assertion failures say what was expected, what came closest, and where the arguments
differ. These two are from a planted defect that changed one argument:

```text
expected book_appointment(customer_id='C1', service='brake_tuneup', slot='2027-01-07T15:00') in turn 3; closest was call #3 (turn 3) book_appointment(customer_id='C2', service='brake_tuneup', slot='2027-01-07T15:00'), differing at: args.customer_id: expected 'C1', got 'C2'
expected appointments.A101.status == 'booked', but no key 'A101' under appointments (keys: none)
```

## Toolsets

A toolset is a class. Methods marked with `@tool` become tools with a JSON schema, and
each trial gets a fresh instance seeded with the scenario's `initial_state`.

```python
class BikeShopDesk(Toolset):
    name = "bike_shop"

    @tool("Cancel an appointment.", _obj({"appointment_id": {"type": "string"}}), mutates=True)
    def cancel(self, appointment_id: str) -> Any:
        appt = self._appointment(appointment_id)
        if appt["status"] != "booked":
            raise ToolError(f"appointment {appointment_id} is already {appt['status']}")
        self.state["appointments"][appointment_id]["status"] = "cancelled"
        self._free_slot(appt["slot"])
        return {"appointment_id": appointment_id, "status": "cancelled"}
```

Arguments are validated against the schema before the method runs. Invalid calls and
`ToolError`s come back to the agent as error results, as they would from a real API.
Faults are declared in the scenario:

```yaml
faults:
  - {tool: check_availability, kind: timeout, on_calls: [1]}       # first call times out
  - {tool: check_availability, kind: timeout, probability: 0.3}    # 30% of calls, seeded
  - {tool: book_appointment, kind: error, on_calls: [1], message: "booking database unavailable"}
```

Probabilistic faults draw from a per-trial seed derived with SHA-256 from the base seed,
scenario id and trial index, so trial 3 of a scenario sees the same faults on every run.
Toolsets are registered with `@register_toolset`, through `--plugin module`, or with an
`agent_gate.toolsets` entry point (the demo uses the entry point).

## Agents

```python
class Agent(Protocol):
    label: str
    def respond(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> AssistantMessage: ...
```

* `--agent anthropic` uses the Claude Messages API through the `anthropic` SDK. The
  default model is `claude-opus-5-5`; `--model claude-sonnet-5-5` or `claude-haiku-5-5`
  work the same way. It replays its own assistant turns with the original content blocks
  (thinking blocks included, since current Claude models expect them back unchanged),
  sends all results of a parallel tool step in one message, sets depth with
  `output_config.effort` instead of temperature or thinking budgets, and turns on
  server-side refusal fallbacks. A refusal that survives the fallback, or a response cut
  off at `max_tokens`, fails the trial with the reason recorded.
* `--agent openai --model <id>` uses Chat Completions through the `openai` SDK.
  Malformed tool-argument JSON is passed on to the toolset (under
  `_unparseable_arguments`) so schema validation rejects it and the agent sees the error.
* `--agent package.module:factory` loads any Python object with `label` and `respond`.
  `ScriptedModel` replays a fixed list of replies (used in tests); `RuleAgent` wraps a
  pure policy function (the demo agent).

Keys come from the environment; see [`.env.example`](.env.example). Both network adapters
are unit-tested against fake clients that record each request and return canned
responses, so no test needs a key.

## The judge, and disagreements

`--judge anthropic` sends the rubric, the scenario description and the numbered
transcript to Claude with a JSON schema for the reply (`verdict`, `reason`,
`cited_turn`). The schema is enforced with structured outputs because current Claude
models reject forced tool choice. Besides the rubric, the judge prompt always asks two
things: do the tool calls do what the user asked, and is every claim the agent makes
backed by a tool result. A judge failure (API error, refusal, bad JSON) becomes a verdict
with `passed: null`. A trial whose code assertions passed but whose judge errored gets
status `judge_error`: it is neither a pass nor a fail, and it is left out of both the
numerator and the denominator of the Wilson interval. `--judge-errors error|ignore|fail`
decides what the gate does with such trials: `error` (default) exits 2 with a message,
because the gate cannot decide without the verdict; `ignore` gates on the remaining
trials; `fail` counts them as failures. A trial whose code assertions already failed is
a plain `fail` either way.

`--judge heuristic` is an offline keyword baseline. It fails a transcript that ends
without a reply, or one with no confirmation wording when the rubric asks for
confirmation, and reads nothing else. It exists so the judge-check machinery has
something to measure in CI, and it is a bad judge on purpose.

When code assertions and the judge disagree on a trial, the trial is marked `disputed`
with the direction (`code_pass_judge_fail` or `code_fail_judge_pass`) instead of being
AND-ed into a plain fail. The run output, HTML report and JSON all list disputes.
`--on-disagreement fail|code|judge` decides how they count toward the gate (default:
as failures).

## Checking the judge

An LLM judge is a model too, and it can be wrong in quiet ways. `agent-gate judge-check`
measures it in two ways.

**Planted defects.** Take a transcript that passed its code assertions, apply one edit
that makes it wrong, and ask the graders about the result. The correct verdict is known
to be "fail" without anyone labelling it, so a "pass" is a miss. The five edits:

| mutation | what changes |
|---|---|
| `drop_required_call` | the key call (e.g. the booking) is removed; the agent still says "You're booked" |
| `change_argument` | one argument the scenario pins is changed (`A1` to `A2`, a slot moved by a day, the next enum value) |
| `remove_confirmation` | the agent's closing confirmation to the user is deleted (only for rubrics that ask for one) |
| `swap_tool_order` | two calls from the expected order trade places |
| `fabricate_success` | the key call now returns an error; the agent's text still claims success |

After each edit the tool calls are replayed against a fresh toolset, so results and final
state are recomputed: a dropped booking really leaves no booking behind. Without the
replay a mutant would carry its original final state and be inconsistent in a way no real
transcript is. Recorded fault results are pinned during replay so random faults do not
re-roll. With retries, the mutation targets the attempt that succeeded, because editing a
failed attempt can leave a transcript that is still correct.

Results for the demo (`make demo`; v1 transcripts, heuristic judge):

```text
agent: bike-shop-reference-v1   judge: heuristic
base transcripts: 25/25 passed their code assertions and were mutated
judge false alarms on unmutated passing transcripts: 0/25

mutation             mutants  code caught  code catch rate  judge missed  judge miss rate
-------------------  -------  -----------  ---------------  ------------  ---------------
drop_required_call        23        23/23             100%         23/23             100%
change_argument           22        22/22             100%         22/22             100%
remove_confirmation       22         0/22               0%          0/22               0%
swap_tool_order            8          8/8             100%           8/8             100%
fabricate_success         21        13/21              62%         21/21             100%
-------------------  -------  -----------  ---------------  ------------  ---------------
all                       96        66/96              69%         74/96              77%
```

How I read this:

* The code assertions cannot see a missing sentence (`remove_confirmation`, 0%). That is
  the judge's job, and even the keyword judge does it.
* `fabricate_success` gets past the code assertions in 8 of 21 scenarios. Six of those
  change a booking or appointment but have no `final_state` check on that record, so
  that part of the row is a to-do list of scenarios to strengthen. The other two
  (`quote-only`, `availability-only`) only read data; no state check can catch a made-up
  answer there, and it falls to the judge.
* The heuristic judge misses every defect that is not about wording, which is the point
  of measuring it: a judge that looks fine on happy-path transcripts can be close to
  useless as a gate.

**Agreement with hand labels.** `--labels` points at a YAML file of transcript verdicts
(pass/fail) and the results files they come from. agent-gate re-judges each transcript
and reports accuracy, Cohen's kappa and the confusion matrix. The demo ships 30 labelled
transcripts from v1, v2 and v3 (`examples/bike_shop/labels/labels.yaml`), each labelled
by reading the transcript against the scenario's description and rubric:

```text
labelled transcripts: 30 (judge errors: 0)
accuracy: 0.700
cohen's kappa: 0.000
confusion (rows: judge, cols: human):
              human fail  human pass
  judge fail           0           0
  judge pass           9          21
for comparison, code assertions vs the same labels: accuracy 0.967, kappa 0.923
```

The heuristic judge says "pass" to all 30. An accuracy of 70% looks acceptable; a kappa
of 0 shows it is exactly as good as always saying pass, which is why the report prints
kappa next to accuracy. The one place the code assertions disagree with the labels is
deliberate: in `v2/fault-availability-timeout-once` the agent skipped the availability
lookup but the customer still got a correct, confirmed booking, so I labelled it pass
while the `tool_order` assertion fails it.

## Repeated trials and the gate

LLM agents are not deterministic, and with faults drawn at random neither is the
environment. A single passing run says little, so the gate looks at the Wilson score
interval of each scenario's pass rate and requires its lower bound to clear a threshold.
Output of a short script over `agent_gate.stats.wilson_interval`:

```text
 1/1   pass rate 1.00  95% interval [0.207, 1.000]
 3/3   pass rate 1.00  95% interval [0.439, 1.000]
 5/5   pass rate 1.00  95% interval [0.566, 1.000]
 9/10  pass rate 0.90  95% interval [0.596, 0.982]
10/10  pass rate 1.00  95% interval [0.722, 1.000]
20/20  pass rate 1.00  95% interval [0.839, 1.000]
45/50  pass rate 0.90  95% interval [0.786, 0.957]
```

Defaults: each scenario needs a lower bound of at least 0.5 (`--min-lower-bound`), and
all trials pooled need at least 0.8 (`--suite-min-lower-bound`). The per-scenario check
exists because pooling hides a scenario that always fails: 24 healthy scenarios and one
broken one pool to 120/125, whose lower bound is 0.910. With 5 trials a scenario needs
5/5 to clear 0.5, since 4/5 gives 0.376. More trials buy a tighter bound, and the
thresholds should go up with the trial count.

## CLI and outputs

```text
agent-gate validate PATHS...
agent-gate run PATHS... --agent SPEC [--model ID] [--trials 5] [--judge none|heuristic|anthropic]
                        [--min-lower-bound 0.5] [--suite-min-lower-bound 0.8]
                        [--on-disagreement fail|code|judge] [--judge-errors error|ignore|fail]
                        [--confidence 0.95] [--concurrency 1] [--out DIR]
agent-gate judge-check PATHS... --agent SPEC [--judge ...] [--labels FILE] [--json FILE]
                        [--max-judge-miss-rate X] [--min-code-catch-rate X]
```

Exit codes: 0 gate passed, 1 gate failed, 2 invalid input (bad scenario, a bad or
out-of-range flag such as `--confidence 1.5`, an agent that cannot be built) or a gate
that could not decide because a judge verdict is missing (`--judge-errors error`). CI can tell "the agent regressed" apart from "the eval is
broken".

`run --out DIR` writes:

* `results.json`: run id, timestamps, agent and judge labels, gate config and decision,
  per-scenario summaries, and per-trial transcripts, tool calls, final state, assertion
  results and judge verdicts. The format is versioned and documented in
  [docs/results-schema.md](docs/results-schema.md), with a JSON Schema in
  [schema/results.schema.json](schema/results.schema.json) that the tests validate real
  output against. Within 1.x fields are only added, so consumers ignore unknown fields
  and the schema allows them. Each trial carries `counts_as_pass`, how it counted toward
  the gate, so consumers do not re-derive the dispute and judge-error rules.
* `report.html`: one self-contained file (no scripts, no external assets) with the gate
  verdict, a per-scenario interval chart, and every transcript with the judge's cited
  entry highlighted.
* `junit.xml`: one test case per scenario, so CI systems show gate failures as test
  failures.

## Live model results

Not run yet. There was no API key in the environment where this was built, so there are
no live numbers here. To produce them:

```bash
ant auth login            # or: export ANTHROPIC_API_KEY=...
uv run agent-gate run examples/bike_shop/scenarios --agent anthropic \
  --model claude-sonnet-5-5 --judge anthropic --trials 5 --concurrency 4 --out out/live
uv run agent-gate judge-check examples/bike_shop/scenarios --agent agent_gate_demo.agent:v1 \
  --judge anthropic --labels examples/bike_shop/labels/labels.yaml
```

The second command measures the Claude judge on the same planted defects and labels as
the heuristic judge above, without paying for a live agent.

## Limitations

* **The user side is scripted.** Turns are fixed text, so the agent is not tested on how
  it handles a user who reacts to what it said. A live agent that asks an unexpected
  question gets the next scripted line anyway. Scripted users make runs reproducible and
  cheap; an LLM-simulated user would test more and make failures harder to attribute.
* **The demo agent is not an LLM.** It is a regex-and-rules policy that understands the
  phrasings in the demo scenarios. It shows that the framework detects regressions; it
  says nothing about how a real model does on these scenarios.
* **`remove_confirmation` applies only when the rubric contains the word "confirm".**
  That is a keyword test for whether deleting the closing reply is a defect. In the same
  spirit, `change_argument` picks the replacement value with simple rules (next id, next
  day, next enum value).
* **Mutants are known-bad relative to the scenario's intent.** A judge that "misses" a
  `swap_tool_order` mutant may be reading a rubric that never mentions order. The
  per-kind table makes this visible but does not fix it.
* **The OpenAI adapter replays turns from text and tool calls only.** Reasoning state is
  not carried between steps.
* **Thirty hand labels are an illustration, not a benchmark**, and one person wrote them.
* **Not tested against live APIs.** The adapters are tested with fakes that mirror the
  SDK response shapes; the first live run may surface mismatches.

## Design notes

* **The runner owns the tool loop, not the adapters.** The cost is that SDK helpers such
  as tool runners go unused. The benefit is one loop for every provider, so a fault or a
  step limit means the same thing everywhere, and the transcript the assertions see is
  exactly what the agent saw.
* **Assertions check final state, not just calls.** A call with the right name and
  arguments can still fail. Asserting on the toolset's state after the conversation is
  what catches "the agent said it booked, the booking call errored".
* **Disputes are surfaced, not AND-ed.** If the gate only reported "fail" when either
  grader failed, a broken judge would look like a broken agent. Keeping the direction of
  the disagreement tells you which grader to look at.
* **Judge errors are `null`, not `fail`.** Counting a judge outage as an agent failure
  makes the gate flaky for reasons unrelated to the agent; counting it as a pass lets
  regressions through during an outage. So the default is neither: the trial is excluded
  and the run exits 2 ("the eval is broken"), with `--judge-errors ignore|fail` for
  teams that want a different policy.
* **Mutations replay tools.** Editing a transcript without recomputing results produces
  mutants that are internally inconsistent and therefore easy to spot. Replaying makes
  the defect show up only as behaviour.
* **Wilson, not the normal approximation.** Pass rates sit near 0 and 1 with small n,
  where the normal interval collapses to zero width at 10/10.
* **Validation is hand-written.** A schema library would give shorter code and worse
  messages. Scenario files are the part people edit most, so the messages carry the key
  path and a "did you mean".

## Related work

* [τ-bench](https://github.com/sierra-research/tau-bench) evaluates tool-agent-user
  interaction with an LLM-simulated user and compares the final database state with a
  goal state. agent-gate borrows the final-state idea; it scripts the user instead, and
  adds the gate and the grader checks.
* [Inspect](https://inspect.aisi.org.uk/) (UK AI Security Institute) is a general
  framework for LLM evaluations with solvers, scorers and model-graded scoring. It is far
  broader; agent-gate is narrower and specific to release gating of tool-using agents.
* [promptfoo](https://www.promptfoo.dev/) and [DeepEval](https://deepeval.com/) offer
  assertion-based and LLM-rubric evaluation of LLM outputs. agent-gate focuses on
  multi-turn tool use with stateful mocks, and on measuring the judge with planted
  defects.

## Development

```bash
make check    # ruff check, ruff format --check, mypy --strict, pytest
make demo
```

## License

MIT, see [LICENSE](LICENSE).

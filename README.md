# agent-gate

[![CI](https://github.com/dominikstefanski/agent-gate/actions/workflows/ci.yml/badge.svg)](https://github.com/dominikstefanski/agent-gate/actions/workflows/ci.yml)

agent-gate runs a tool-calling LLM agent through scripted conversations, grades each run
with code assertions and an optional LLM judge, and turns repeated trials into a
pass/fail release decision. It also measures the graders. It plants known defects in
passing transcripts and counts how many each grader misses, and it compares judge
verdicts with hand labels.

I built it because the judge is usually the least tested part of an agent eval, and I
wanted a number for how often it lets a broken transcript through.

On the offline demo (25 scenarios, 5 trials each) the gate passes a reference agent, v1,
and fails two seeded regressions: v2 skips the availability check before booking, and v3
books and reschedules without asking the customer to confirm.

| agent | trials passed | 95% Wilson interval | gate | exit code |
|---|---|---|---|---|
| v1 | 125/125 | [0.970, 1.000] | passed | 0 |
| v2 | 90/125 | [0.636, 0.791] | failed (7 scenarios) | 1 |
| v3 | 35/125 | [0.209, 0.364] | failed (18 scenarios) | 1 |

Of 96 defects planted in v1's passing transcripts, the code assertions catch 66 and a
keyword baseline judge misses 74 ([planted defects](#planted-defects)).

## Quickstart

Needs Python 3.12+ and [uv](https://docs.astral.sh/uv/). No API key.

```bash
git clone https://github.com/dominikstefanski/agent-gate.git && cd agent-gate
uv sync
make demo
```

`make demo` validates the 25 demo scenarios, runs the three versions of the reference
agent through them (5 trials each), and runs the judge checks. It exits 0 when v1 passes
the gate and v2 and v3 fail it. HTML reports land in `out/demo/v1/report.html` (and
`v2`, `v3`).

To run one version:

```bash
uv run agent-gate run examples/bike_shop/scenarios --agent agent_gate_demo.agent:v2 \
  --trials 5 --judge heuristic --out out/v2
echo $?   # 1: gate failed
```

## How it works

```mermaid
flowchart LR
    Y[scenario YAML] --> V[validator]
    V --> R[runner: user turns + tool loop]
    T[mock toolset with faults] <--> R
    A[agent: Claude / OpenAI / rule agent] <--> R
    R --> E[episode: transcript, calls, final state]
    E --> C[code assertions]
    E --> J[LLM judge]
    C --> G[pass / fail / disputed]
    J --> G
    G --> W[N trials: Wilson lower bound gate]
    W --> O[results.json, report.html, junit.xml, exit code]
    E --> M[mutation engine]
    M --> C
    M --> J
    M --> K[judge-check: miss rates, kappa vs labels]
```

A scenario is a YAML file with the user's turns, a mock toolset and its starting state,
and what must be true at the end. An agent is one function: messages and tool schemas in,
one assistant message out. The runner executes the tool calls and calls the agent again
until it replies without any, so Claude, OpenAI models and the offline rule agent all go
through the same loop.

Code assertions check the tool calls and the toolset's final state. If the scenario has a
rubric, the judge grades the transcript too. When the two disagree, the trial is marked
`disputed` with the direction, and `--on-disagreement` decides how it counts. The gate
takes the Wilson interval of each scenario's pass rate and of all trials pooled, and
requires the lower bounds to clear 0.5 and 0.8 by default. With 5 trials a scenario needs
5/5, since 4/5 gives a lower bound of 0.376.

The CLI exits 0 when the gate passes, 1 when it fails, and 2 when the eval itself could
not run or decide. Reference docs:

- [docs/scenarios.md](docs/scenarios.md): scenario format, matchers, validation, toolsets, faults
- [docs/cli.md](docs/cli.md): commands, exit codes, agent adapters, output files
- [docs/grading.md](docs/grading.md): judge backends, disputes, judge errors, gate thresholds, mutations
- [docs/results-schema.md](docs/results-schema.md): the `results.json` format
- [docs/design.md](docs/design.md): design decisions and related work

## A scenario

`examples/bike_shop/scenarios/reschedule-happy.yaml`:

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

`turn: 3` means the reschedule call has to happen in the third user turn, after the
customer says yes, so an agent that reschedules a turn early fails. The `final_state`
checks read the toolset state after the conversation, which catches an agent that says it
moved the appointment when the call failed.

## Results

The demo is the appointment desk of a fictional bike repair shop, with made-up customers
and January 2027 dates. The agent is a rule-based stand-in for an LLM in three versions.
v1 looks the customer up, checks availability, reads the details back and waits for a yes
before booking, rescheduling or cancelling. It retries timeouts and tells the customer
when a tool fails. v2 skips the availability lookup when booking. v3 books and
reschedules without asking the customer to confirm. The gate table above comes from
`make demo` with the heuristic judge.

Part of the v2 output:

```text
PASS  availability-only                 5/5   [0.566, 1.000]
FAIL  book-brake-happy                  0/5   [0.000, 0.434]  disputed 5
      trial 0: expected order ['find_customer', 'check_availability', 'book_appointment']; actual sequence [find_customer, book_appointment]; 'check_availability' was never called (searched after call #1)
...
suite: 90/125 trials passed, 95% Wilson interval [0.636, 0.791]
disagreements between code assertions and judge: 35 trial(s)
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

v2 passes 18 of 25 scenarios. In five of them (`book-name-asked-later`,
`book-wheel-matchers` and three fault scenarios) it books without checking availability
and passes anyway, because those scenarios have no `tool_order` expectation. I left
those gaps in. The mutation check below finds the same kind of hole mechanically.

### Planted defects

`agent-gate judge-check` takes each transcript that passed its code assertions, applies
one edit that makes it wrong, replays the tool calls so results and final state match the
edit, and asks both graders about the mutant. The right verdict is fail by construction,
so a pass counts as a miss. The five edits are described in
[docs/grading.md](docs/grading.md#mutations). On v1 transcripts with the heuristic judge:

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

Code assertions cannot see a missing sentence, so they catch none of the
`remove_confirmation` mutants. That one is the judge's job, and even the keyword judge
does it. `fabricate_success` gets past the code assertions in 8 of 21 scenarios. Six of
those change a booking or appointment but have no `final_state` check on that record, so
they are scenarios I should strengthen. The other two (`quote-only`,
`availability-only`) only read data, and a made-up answer there can only be caught by the
judge.

The heuristic judge catches the wording defect and misses everything else. It is a
keyword baseline, weak on purpose so the measurement has something to find.

### Hand labels

`--labels` points at a YAML file of pass/fail verdicts on saved transcripts. The demo
ships 30 transcripts from v1, v2 and v3 in `examples/bike_shop/labels/labels.yaml`,
labelled by reading each transcript against the scenario's description and rubric.
Thirty labels are an illustration and too few to be a benchmark.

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

The heuristic judge says pass to all 30. That scores 70% accuracy and a kappa of 0, the
same as always answering pass, which is why the report prints kappa next to accuracy.
The code assertions disagree with one label. In `v2/fault-availability-timeout-once` the
agent skipped the availability lookup but the customer still got a correct, confirmed
booking, so the label is pass and the `tool_order` assertion fails it.

## Live model results

Not run yet. I had no API key where this was built, so there are no live numbers. To
produce them:

```bash
cp .env.example .env      # then set ANTHROPIC_API_KEY in .env
uv run --env-file .env agent-gate run examples/bike_shop/scenarios --agent anthropic \
  --model claude-sonnet-5-5 --judge anthropic --trials 5 --concurrency 4 --out out/live
uv run --env-file .env agent-gate judge-check examples/bike_shop/scenarios \
  --agent agent_gate_demo.agent:v1 --judge anthropic \
  --labels examples/bike_shop/labels/labels.yaml
```

The second command measures the Claude judge on the same planted defects and labels as
the heuristic judge above, without paying for a live agent.

## Limitations

- The user side is scripted. A live agent that asks an unexpected question still gets the
  next scripted line. An LLM-simulated user would test more and make failures harder to
  attribute.
- The demo agent is a regex-and-rules policy that understands the phrasings in the demo
  scenarios. It shows that the framework detects regressions and says nothing about how
  a real model does on these scenarios.
- Neither network adapter has run against a live API. The Anthropic adapter is tested
  through the real SDK with a mocked HTTP transport and the OpenAI adapter against a fake
  client, so the first live run may surface mismatches. The OpenAI adapter also drops
  reasoning state between steps.
- A mutant is wrong by the scenario's intent, which the rubric may leave unstated. A judge
  that misses a `swap_tool_order` mutant may be reading a rubric that never mentions
  order.
- `remove_confirmation` applies only when the rubric contains the word "confirm", and
  `change_argument` picks the replacement value with simple rules.

## Development

```bash
make check    # ruff check, ruff format --check, mypy --strict, pytest
make demo
```

## License

MIT, see [LICENSE](LICENSE).

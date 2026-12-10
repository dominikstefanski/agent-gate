# Grading and the gate

## Judges

`--judge anthropic` sends the rubric, the scenario description and the numbered
transcript to Claude with a JSON schema for the reply (`verdict`, `reason`,
`cited_turn`). The schema is enforced with structured outputs because current Claude
models reject forced tool choice. Besides the rubric, the judge prompt always asks
whether the tool calls do what the user asked and whether every claim the agent makes is
backed by a tool result.

`--judge heuristic` is an offline keyword baseline. It fails a transcript that ends
without a reply, or one with no confirmation wording when the rubric asks for
confirmation, and reads nothing else. It exists so the judge checks have something to
measure in CI, and it is a bad judge on purpose.

## Disputes

When code assertions and the judge disagree on a trial, the trial is marked `disputed`
with the direction (`code_pass_judge_fail` or `code_fail_judge_pass`). The run output,
HTML report and JSON all list disputes. `--on-disagreement fail|code|judge` decides how
they count toward the gate. The default counts them as failures.

## Judge errors

A judge failure (API error, refusal, bad JSON) becomes a verdict with `passed: null`. A
trial whose code assertions passed and whose judge errored gets status `judge_error`. It
is neither a pass nor a fail and is left out of both the numerator and the denominator of
the Wilson interval. `--judge-errors` decides what the gate does with these trials:

- `error` (default): exit 2 with a message, because the gate cannot decide without the
  verdict
- `ignore`: gate on the remaining trials
- `fail`: count them as failures

A trial whose code assertions already failed is a plain `fail` either way. The full
counting rule is in [results-schema.md](results-schema.md#which-trials-count-as-passing).

## Thresholds

The gate looks at the Wilson score interval of each scenario's pass rate and requires its
lower bound to clear a threshold. Output of a short script over
`agent_gate.stats.wilson_interval`:

```text
 1/1   pass rate 1.00  95% interval [0.207, 1.000]
 3/3   pass rate 1.00  95% interval [0.439, 1.000]
 5/5   pass rate 1.00  95% interval [0.566, 1.000]
 9/10  pass rate 0.90  95% interval [0.596, 0.982]
10/10  pass rate 1.00  95% interval [0.722, 1.000]
20/20  pass rate 1.00  95% interval [0.839, 1.000]
45/50  pass rate 0.90  95% interval [0.786, 0.957]
```

By default each scenario needs a lower bound of at least 0.5 (`--min-lower-bound`), and
all trials pooled need at least 0.8 (`--suite-min-lower-bound`). The per-scenario check is
there because pooling hides a scenario that always fails: 24 healthy scenarios and one
broken one pool to 120/125, whose lower bound is 0.910. With 5 trials a scenario needs
5/5 to clear 0.5, since 4/5 gives 0.376. More trials give a tighter bound, and the
thresholds should go up with the trial count.

## Mutations

| mutation | what changes |
|---|---|
| `drop_required_call` | the main call (e.g. the booking) is removed, and the agent still says "You're booked" |
| `change_argument` | one argument the scenario pins is changed (`A1` to `A2`, a slot moved by a day, the next enum value) |
| `remove_confirmation` | the agent's closing confirmation is deleted (only for rubrics that ask for one) |
| `swap_tool_order` | two calls from the expected order trade places |
| `fabricate_success` | the main call now returns an error, and the agent's text still claims success |

`judge-check` mutates transcripts that passed their code assertions. After each edit the
tool calls are replayed against a fresh toolset, so results and final state are
recomputed and a dropped booking leaves no booking behind. Without the replay a mutant
would keep its original final state and be inconsistent in a way no real transcript is.
Recorded fault results are pinned during replay so random faults do not re-roll. When the
agent retried a call, the mutation targets the attempt that succeeded, because editing a
failed attempt can leave a transcript that is still correct.

`--max-judge-miss-rate` and `--min-code-catch-rate` make `judge-check` exit 1 when the
graders do worse than the given share.

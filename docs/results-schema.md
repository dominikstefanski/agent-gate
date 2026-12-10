# Results JSON format (schema version 1.0)

`agent-gate run --out DIR` writes `DIR/results.json`. The machine-readable definition is
[`schema/results.schema.json`](../schema/results.schema.json) (JSON Schema draft 2020-12);
the test suite validates real output against it, so this page and the schema describe
what the code actually writes.

A consumer should check `schema_version` first (the major version is the part before the
dot). Additive changes (new optional fields) keep the major version; renamed or removed
fields, or a changed meaning, bump it.

**Unknown fields.** Within 1.x a new optional field can appear on any object, so a
consumer must ignore fields it does not know, and treat a documented field that is absent
(written by an older version) as described in its row. The published schema follows the
same rule: no object in it sets `additionalProperties: false`, so a file with extra
fields still validates. What stays strict is the shape of the fields that are listed:
types, enums, required fields and the `expect` entries (exactly one key each). The test
suite checks agent-gate's own output against a strict copy of the schema (every object
closed), so every field the code writes is listed in the schema and on this page.

## Top level

| field | type | meaning |
|---|---|---|
| `schema_version` | `"1.0"` | format version |
| `run_id` | string | 12 hex chars, unique per run |
| `started_at`, `finished_at` | string | ISO 8601 UTC timestamps, second precision, read from the wall clock (nothing is pinned). A short run, such as one demo run of the offline reference agent, starts and finishes within the same second, and runs started back to back can share a `started_at`; use `run_id`, not the timestamp, to tell runs apart |
| `agent.label` | string | e.g. `anthropic:claude-opus-5-5`, `bike-shop-reference-v1` |
| `judge` | object or null | `{"label": "anthropic:claude-opus-5-5"}`; null when no judge ran |
| `config.trials_per_scenario` | int | N |
| `config.base_seed` | int | base for per-trial seeds |
| `config.gate` | object | `min_lower_bound`, `suite_min_lower_bound`, `confidence`, `on_disagreement` (`fail` / `code` / `judge`), `judge_errors` (`fail` / `error` / `ignore`, default `error`; absent in files written before it existed) |
| `gate.passed` | bool | the release decision |
| `gate.incomplete` | bool | true when a trial has no judge verdict and `judge_errors` is `error`: the gate could not decide, the CLI exits 2 and `passed` is false. Absent in older files (treat as false) |
| `gate.reasons` | string[] | why it failed (empty when it passed) |
| `gate.suite` | rate | all trials pooled (see *rate* below) |
| `scenarios` | scenario[] | one entry per scenario, in run order |
| `trials` | trial[] | one entry per (scenario, trial) |
| `metadata` | object | free-form; empty today |

A *rate* is `{trials, graded, passes, pass_rate, ci_low, ci_high}`, where `ci_low`/`ci_high`
is the Wilson score interval at `config.gate.confidence`. `passes` counts trials that count
as passing under the disagreement policy. `graded` is the Wilson denominator: `trials`
minus the trials whose judge errored, unless `judge_errors` is `fail` (then it equals
`trials`); `pass_rate` is `passes / graded`. `graded` is additive and absent in older
files (treat as `trials`).

## scenario

| field | type | meaning |
|---|---|---|
| `id`, `description`, `toolset` | string | from the YAML file |
| `source` | string or null | path of the YAML file as given on the command line |
| `tags` | string[] | from the YAML file |
| `turns` | string[] | the scripted user messages |
| `rubric` | string or null | judge rubric |
| `expect` | object[] | normalised expectations, same shape as the YAML (`{"tool_called": {...}}`) |
| `summary` | object | a *rate* plus `disputed`, `judge_errors` (counts) and `gate_passed` (bool) |

## trial

| field | type | meaning |
|---|---|---|
| `scenario_id` | string | |
| `trial` | int | 0-based index |
| `seed` | int | seed used for this trial's fault injection |
| `counts_as_pass` | bool or null | how this trial counted toward the gate under the run's `config.gate` (see *Which trials count as passing*): true or false, or null when the trial was left out of the statistics. Absent in older files (derive it with the rule below) |
| `status` | enum | `pass`, `fail`, `disputed` (code and judge disagree), `judge_error` (code passed, judge produced no verdict: unconfirmed, reported apart from `fail` and left out of the Wilson numerator and denominator unless `judge_errors` is `fail`) |
| `disagreement` | enum or null | `code_pass_judge_fail` or `code_fail_judge_pass` when `status` is `disputed` |
| `code_passed` | bool | all code assertions passed and the agent did not raise |
| `error` | string or null | exception raised by the agent, if any (the trial stops there) |
| `transcript` | event[] | the conversation, numbered; judges cite these indices |
| `tool_calls` | object[] | flat list in call order: `index` (0-based position in this list), `turn`, `id`, `name`, `args`, `result`, `is_error`, `error_kind`, `injected_fault` |
| `final_state` | object | toolset state after the last turn |
| `assertions` | object[] | `kind`, `passed`, `message`, `expected`, `actual`, `diff` (string[] of per-path differences), `call_index` (see below) |
| `judge_verdict` | object or null | `passed` (bool, or null on judge error), `reason`, `cited_turn` (transcript index or null), `judge`, `error` |

### Call numbering: 0-based fields, 1-based messages

`tool_calls[].index` and `assertions[].call_index` count from 0. The human-readable
`assertions[].message` counts calls from 1, the way a person reads a list: "closest was
call #3 (turn 2)" refers to `tool_calls[2]`. Transcript `index` is 0-based too; `turn` is
1-based everywhere.

### assertion `call_index`

The 0-based index into `tool_calls` of the one call an assertion result is about, or null
when it is about no single call. Absent in older files (treat as null). It is set for:

| kind | result | `call_index` |
|---|---|---|
| `tool_called` | passed (no `times`) | the first call that matched |
| `tool_called` | failed: arguments matched but in the wrong turn | the first such call |
| `tool_called` | failed: no call matched the arguments | the closest call by name (the one in the message and `diff`) |
| `tool_not_called` | failed | the first banned call found |

It is null for `tool_called` with `times` (the result is about a count; the message lists
the calls), for a `tool_called` whose tool was never called, for `tool_order`,
`final_state`, `agent_error`, and for a passing `tool_not_called`.

### event

Every event has `index` (0-based position in `transcript`), `type` and `turn` (1-based
user turn). By type:

| type | extra fields |
|---|---|
| `user` | `text` |
| `assistant` | `text` (may be empty), `tool_calls` (`[{id, name, args}]`) |
| `tool_result` | `call_id`, `name`, `output` (any JSON), `is_error`, `error_kind` |
| `note` | `text`, e.g. `turn ended: max_steps` |

`error_kind` is one of `timeout` / `error` (scripted fault), `invalid_args` (failed the
tool's JSON schema), `tool_error` (the tool raised a domain error), `unknown_tool`, or
null.

## Which trials count as passing

The gate computes, per scenario and pooled over the suite, `passes` (the Wilson
numerator) and `graded` (the denominator). Each trial counts as follows; this is
`trial_counts_as_pass` in `src/agent_gate/gate.py`, and its value is written to
`trials[].counts_as_pass`.

| `status` | `on_disagreement` (`--on-disagreement`) | `judge_errors` (`--judge-errors`) | counts as |
|---|---|---|---|
| `pass` | any | any | pass |
| `fail` | any | any | fail |
| `disputed`, `code_pass_judge_fail` | `fail` (default) | any | fail |
| `disputed`, `code_pass_judge_fail` | `code` | any | pass |
| `disputed`, `code_pass_judge_fail` | `judge` | any | fail |
| `disputed`, `code_fail_judge_pass` | `fail` (default) | any | fail |
| `disputed`, `code_fail_judge_pass` | `code` | any | fail |
| `disputed`, `code_fail_judge_pass` | `judge` | any | pass |
| `judge_error` | any | `error` (default) | left out (null); the run is marked `incomplete`, `passed` is false and the CLI exits 2 |
| `judge_error` | any | `ignore` | left out (null); the gate decides on the remaining trials |
| `judge_error` | any | `fail` | fail |

So `passes` is the number of trials with `counts_as_pass` true and `graded` the number
with a non-null value. A disputed trial counts as a pass only when the policy names the
grader that passed it; under `fail` both kinds count as failures. A trial whose code
assertions failed and whose judge errored is `fail`, not `judge_error`. A scenario with
`graded` 0 never passes the gate.

## Notes for a viewer

* Show `status` and `disagreement` together; a disputed trial is the interesting case.
* `judge_verdict.cited_turn` indexes `transcript`; highlight that event.
* `tool_calls[].injected_fault` marks failures the scenario planted, as opposed to
  failures caused by the agent's own arguments.

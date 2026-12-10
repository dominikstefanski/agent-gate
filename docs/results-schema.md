# Results JSON format (schema version 1.0)

`agent-gate run --out DIR` writes `DIR/results.json`. The machine-readable definition is
[`schema/results.schema.json`](../schema/results.schema.json) (JSON Schema draft 2020-12);
the test suite validates real output against it, so this page and the schema describe
what the code actually writes.

A consumer should check `schema_version` first. Additive changes (new optional fields)
keep the major version; renamed or removed fields bump it.

## Top level

| field | type | meaning |
|---|---|---|
| `schema_version` | `"1.0"` | format version |
| `run_id` | string | 12 hex chars, unique per run |
| `started_at`, `finished_at` | string | ISO 8601 UTC timestamps, second precision |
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
| `status` | enum | `pass`, `fail`, `disputed` (code and judge disagree), `judge_error` (code passed, judge produced no verdict: unconfirmed, reported apart from `fail` and left out of the Wilson numerator and denominator unless `judge_errors` is `fail`) |
| `disagreement` | enum or null | `code_pass_judge_fail` or `code_fail_judge_pass` when `status` is `disputed` |
| `code_passed` | bool | all code assertions passed and the agent did not raise |
| `error` | string or null | exception raised by the agent, if any (the trial stops there) |
| `transcript` | event[] | the conversation, numbered; judges cite these indices |
| `tool_calls` | object[] | flat list: `index`, `turn`, `id`, `name`, `args`, `result`, `is_error`, `error_kind`, `injected_fault` |
| `final_state` | object | toolset state after the last turn |
| `assertions` | object[] | `kind`, `passed`, `message`, `expected`, `actual`, `diff` (string[] of per-path differences) |
| `judge_verdict` | object or null | `passed` (bool, or null on judge error), `reason`, `cited_turn` (transcript index or null), `judge`, `error` |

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

## Notes for a viewer

* Show `status` and `disagreement` together; a disputed trial is the interesting case.
* `judge_verdict.cited_turn` indexes `transcript`; highlight that event.
* `tool_calls[].injected_fault` marks failures the scenario planted, as opposed to
  failures caused by the agent's own arguments.

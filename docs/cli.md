# CLI, agents and outputs

```text
agent-gate validate PATHS...
agent-gate run PATHS... --agent SPEC [--model ID] [--trials 5] [--judge none|heuristic|anthropic]
                        [--min-lower-bound 0.5] [--suite-min-lower-bound 0.8]
                        [--on-disagreement fail|code|judge] [--judge-errors error|ignore|fail]
                        [--confidence 0.95] [--concurrency 1] [--out DIR]
agent-gate judge-check PATHS... --agent SPEC [--judge ...] [--labels FILE] [--json FILE]
                        [--max-judge-miss-rate X] [--min-code-catch-rate X]
```

`agent-gate <command> --help` lists every flag.

Exit codes:

- 0: gate passed
- 1: gate failed
- 2: invalid input (bad scenario, a bad or out-of-range flag such as `--confidence 1.5`,
  an agent that cannot be built), or a gate that could not decide because a judge verdict
  is missing (`--judge-errors error`)

So CI can tell a regressed agent apart from a broken eval.

## Agents

```python
class Agent(Protocol):
    label: str
    def respond(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> AssistantMessage: ...
```

`--agent anthropic` uses the Claude Messages API through the `anthropic` SDK. The default
model is `claude-opus-5-5`, and `--model claude-sonnet-5-5` or `claude-haiku-5-5` work
the same way. The adapter replays its own assistant turns with the original content
blocks, thinking blocks included, since current Claude models expect them back
unchanged. It sends all results of a parallel tool step in one message, sets depth with
`output_config.effort` instead of temperature or thinking budgets, and turns on
server-side refusal fallbacks for models that have them (Haiku does not). A refusal that
survives the fallback, or a response cut off at `max_tokens` or the context window, fails
the trial with the reason recorded.

`--agent openai --model <id>` uses Chat Completions through the `openai` SDK. Malformed
tool-argument JSON is passed on to the toolset under `_unparseable_arguments`, so schema
validation rejects it and the agent sees the error.

`--agent package.module:factory` loads any Python object with `label` and `respond`.
`ScriptedModel` replays a fixed list of replies (used in tests). `RuleAgent` wraps a pure
policy function (the demo agent).

Keys come from the environment: `ANTHROPIC_API_KEY` and `OPENAI_API_KEY`. To keep them in
a file, copy [`.env.example`](../.env.example) to `.env` and run
`uv run --env-file .env agent-gate ...`. No test needs a key. The Anthropic adapter is
tested through the real SDK with a mocked HTTP transport, and both adapters against fake
clients that record each request and return canned responses.

## Output files

`run --out DIR` writes three files.

`results.json` has the run id, timestamps, agent and judge labels, gate config and
decision, per-scenario summaries, and per-trial transcripts, tool calls, final state,
assertion results and judge verdicts. The format is versioned and documented in
[results-schema.md](results-schema.md), with a JSON Schema in
[schema/results.schema.json](../schema/results.schema.json) that the tests validate real
output against. Within 1.x fields are only added, so consumers should ignore unknown
fields, and the schema allows them. Each trial carries `counts_as_pass`, how it counted
toward the gate, so consumers do not have to re-derive the dispute and judge-error rules.

`report.html` is one self-contained file (no scripts, no external assets) with the gate
verdict, a per-scenario interval chart, and every transcript with the judge's cited entry
highlighted.

`junit.xml` has one test case per scenario, so CI systems show gate failures as test
failures.

# Scenarios and toolsets

A scenario file has `id`, `description`, `toolset`, `initial_state`, `turns` (each a
mapping with one key, `user`), `expect` and an optional `judge.rubric`. The README shows a
full example.

## Expectations

| key | passes when |
|---|---|
| `tool_called` | some call to `name` matches `args`. Optional: `match: exact` (default `subset`), `turn` (1-based user turn the call must happen in), `times` (exact number of matching calls) |
| `tool_not_called` | no call to `name` matches `args` (no call at all if `args` is omitted) |
| `tool_order` | the names appear as a subsequence of the call sequence |
| `final_state` | the value at a dotted `path` in the toolset state `equals` the expected value, or is `absent: true` |

Expected values can contain matchers instead of literals, so a scenario does not have to
pin every argument: `{$regex: "^2027-01-08T1[01]:"}`, `{$any: true}`,
`{$type: string}`, `{$contains: "10:00"}`, `{$one_of: [a, b]}`. `subset` matching
ignores keys the expectation does not mention, at any depth, and `exact` reports them.
Booleans never equal integers, unlike in Python.

Other optional keys: `faults` (scripted tool failures, below), `max_steps` (tool-loop cap
per turn, default 8) and `tags`.

## Validation

`agent-gate validate` runs two passes and reports every problem in a file at once, with
the key path. The first pass checks structure:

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

Assertion failures give what was expected, the closest call, and where the arguments
differ. These two come from a planted defect that changed one argument:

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
`ToolError`s go back to the agent as error results, as they would from a real API.

Register a toolset with `@register_toolset`, through `--plugin module`, or with an
`agent_gate.toolsets` entry point. The demo uses the entry point.

## Faults

```yaml
faults:
  - {tool: check_availability, kind: timeout, on_calls: [1]}       # first call times out
  - {tool: check_availability, kind: timeout, probability: 0.3}    # 30% of calls, seeded
  - {tool: book_appointment, kind: error, on_calls: [1], message: "booking database unavailable"}
```

Probabilistic faults draw from a per-trial seed derived with SHA-256 from the base seed,
scenario id and trial index, so trial 3 of a scenario sees the same faults on every run.

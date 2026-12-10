# Design notes

The runner owns the tool loop, and the adapters only translate one step. SDK helpers such
as tool runners go unused as a result. In exchange there is one loop for every provider,
so a fault or a step limit means the same thing everywhere, and the transcript the
assertions see is exactly what the agent saw.

Assertions check the final toolset state as well as the calls. A call with the right name
and arguments can still fail, and the state check is what catches an agent that says it
booked when the booking call errored.

Disagreements between the code assertions and the judge are reported as disputes. If the
gate only reported "fail" when either grader failed, a broken judge would look like a
broken agent. The direction of the disagreement tells you which grader to look at.

A judge error is `null`. Counting a judge outage as an agent failure makes the gate flaky
for reasons unrelated to the agent, and counting it as a pass lets regressions through
during an outage. So by default the trial is excluded and the run exits 2, with
`--judge-errors ignore|fail` for anyone who wants a different policy.

Mutations replay the tools. A transcript edited without recomputing the results is
internally inconsistent and easy to spot. After the replay the defect shows up only as
behavior.

The interval is Wilson because pass rates sit near 0 and 1 with small n, where the normal
approximation collapses to zero width at 10/10.

Scenario validation is hand-written. A schema library would mean shorter code and worse
messages, and scenario files are the part people edit most, so the messages carry the key
path and a "did you mean".

## Related work

[τ-bench](https://github.com/sierra-research/tau-bench) evaluates tool-agent-user
interaction with an LLM-simulated user and compares the final database state with a goal
state. agent-gate borrows the final-state idea, scripts the user instead, and adds the
gate and the grader checks.

[Inspect](https://inspect.aisi.org.uk/) (UK AI Security Institute) is a general framework
for LLM evaluations with solvers, scorers and model-graded scoring. It is far broader.
agent-gate only does release gating of tool-using agents.

[promptfoo](https://www.promptfoo.dev/) and [DeepEval](https://deepeval.com/) offer
assertion-based and LLM-rubric evaluation of LLM outputs. agent-gate focuses on
multi-turn tool use with stateful mocks, and on measuring the judge with planted defects.

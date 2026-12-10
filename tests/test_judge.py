from types import SimpleNamespace

from agent_gate.judge import (
    VERDICT_SCHEMA,
    AnthropicJudge,
    HeuristicJudge,
    JudgeRequest,
    build_prompt,
    parse_verdict,
)

EVENTS = [
    {"index": 0, "type": "user", "turn": 1, "text": "cancel my appointment"},
    {
        "index": 1,
        "type": "assistant",
        "turn": 1,
        "text": "",
        "tool_calls": [{"id": "c1", "name": "cancel", "args": {"appointment_id": "A1"}}],
    },
    {
        "index": 2,
        "type": "tool_result",
        "turn": 1,
        "call_id": "c1",
        "name": "cancel",
        "output": {"error": "timed out"},
        "is_error": True,
        "error_kind": "timeout",
    },
    {"index": 3, "type": "assistant", "turn": 1, "text": "Done, it's cancelled.", "tool_calls": []},
]
REQ = JudgeRequest("s1", "Cancel flow", "Agent must confirm the cancellation.", EVENTS)


def test_parse_verdict_valid_and_out_of_range_citation():
    v = parse_verdict('{"verdict": "fail", "reason": "claims success", "cited_turn": 3}', 4, "j")
    assert v.passed is False and v.cited_turn == 3
    v = parse_verdict('{"verdict": "pass", "reason": "ok", "cited_turn": 99}', 4, "j")
    assert v.passed is True and v.cited_turn is None
    assert "out of range" in v.reason


def test_parse_verdict_errors_are_not_verdicts():
    assert parse_verdict("I think it passes", 4, "j").passed is None
    assert parse_verdict('{"verdict": "maybe"}', 4, "j").error is not None
    wrapped = parse_verdict('Sure: {"verdict": "pass", "reason": "r", "cited_turn": 0}', 4, "j")
    assert wrapped.passed is True


def test_prompt_contains_rubric_and_numbered_transcript():
    prompt = build_prompt(REQ)
    assert "<rubric>\nAgent must confirm the cancellation.\n</rubric>" in prompt
    assert '[1] ASSISTANT CALLS cancel({"appointment_id": "A1"})' in prompt
    assert '[2] TOOL RESULT cancel ERROR: {"error": "timed out"}' in prompt


class FakeMessages:
    def __init__(self, response):
        self.response = response
        self.kwargs = None

    def create(self, **kwargs):
        self.kwargs = kwargs
        return self.response


def fake_client(response):
    msgs = FakeMessages(response)
    return SimpleNamespace(messages=msgs, beta=SimpleNamespace(messages=msgs)), msgs


def response(text, stop="end_turn"):
    return SimpleNamespace(
        stop_reason=stop,
        stop_details=SimpleNamespace(category="cyber") if stop == "refusal" else None,
        content=[
            SimpleNamespace(type="thinking", thinking=""),
            SimpleNamespace(type="text", text=text),
        ],
    )


def test_anthropic_judge_request_shape_and_parsing():
    client, msgs = fake_client(
        response('{"verdict": "fail", "reason": "claims success after timeout", "cited_turn": 3}')
    )
    judge = AnthropicJudge(client=client)
    v = judge.grade(REQ)
    assert v.passed is False and v.cited_turn == 3 and v.judge == "anthropic:claude-opus-5-5"
    k = msgs.kwargs
    assert k["model"] == "claude-opus-5-5"
    assert k["output_config"]["format"] == {"type": "json_schema", "schema": VERDICT_SCHEMA}
    assert k["output_config"]["effort"] == "high"
    assert k["fallbacks"] == "default" and k["betas"] == ["server-side-fallback-2026-07-01"]
    assert "tool_choice" not in k and "temperature" not in k and "thinking" not in k


def test_anthropic_judge_refusal_and_exception_become_errors():
    client, _ = fake_client(response("", stop="refusal"))
    v = AnthropicJudge(client=client).grade(REQ)
    assert v.passed is None and "refused" in (v.error or "")

    class Boom:
        def create(self, **kwargs):
            raise RuntimeError("network down")

    broken = SimpleNamespace(messages=Boom(), beta=SimpleNamespace(messages=Boom()))
    v = AnthropicJudge(client=broken, use_fallbacks=False).grade(REQ)
    assert v.passed is None and "network down" in (v.error or "")


def test_heuristic_judge_reads_wording_not_tool_results():
    # The transcript claims a cancellation that timed out. The heuristic passes it,
    # which is exactly the weakness judge-check is meant to expose.
    v = HeuristicJudge().grade(REQ)
    assert v.passed is True
    no_reply = JudgeRequest("s1", "", "Agent must confirm.", EVENTS[:3])
    assert HeuristicJudge().grade(no_reply).passed is False

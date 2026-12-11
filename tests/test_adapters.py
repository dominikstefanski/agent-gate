"""Network adapters tested against fake clients: request shapes in, parsed turns out."""

import json
from types import SimpleNamespace

import pytest

from agent_gate.agents.anthropic import AnthropicAgent, to_anthropic_messages
from agent_gate.agents.base import AgentError
from agent_gate.agents.loader import load_agent
from agent_gate.agents.openai import OpenAIAgent, to_openai_messages
from agent_gate.assertions import evaluate
from agent_gate.judge import make_judge
from agent_gate.runner import run_trial
from agent_gate.types import (
    AssistantMessage,
    Message,
    ToolCall,
    ToolResult,
    ToolResultsMessage,
    UserMessage,
)
from tests.conftest import NotesDesk, make_scenario


def block(kind, **fields):
    return SimpleNamespace(type=kind, **fields)


class FakeAnthropic:
    """Returns queued responses and records every request."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []
        self.messages = self
        self.beta = SimpleNamespace(messages=self)

    def create(self, **kwargs):
        self.requests.append(kwargs)
        return self.responses.pop(0)


def anthropic_response(*content, stop="end_turn"):
    return SimpleNamespace(content=list(content), stop_reason=stop, stop_details=None)


def test_anthropic_tool_loop_against_fake_client(scenario):
    thinking = block("thinking", thinking="", signature="sig-1")
    client = FakeAnthropic(
        [
            anthropic_response(
                thinking,
                block("tool_use", id="tu_1", name="lookup", input={"key": "a"}),
                stop="tool_use",
            ),
            anthropic_response(block("text", text="Note a is 'old'. Change it to 'new'?")),
            anthropic_response(
                block("tool_use", id="tu_2", name="write", input={"key": "a", "value": "new"}),
                stop="tool_use",
            ),
            anthropic_response(block("text", text="Done: note a is now 'new'.")),
        ]
    )
    agent = AnthropicAgent(system="be careful", client=client)
    episode = run_trial(scenario, agent, toolset_cls=NotesDesk)
    assert all(r.passed for r in evaluate(scenario, episode))

    first, second = client.requests[0], client.requests[1]
    assert first["model"] == "claude-opus-5-5"
    assert first["system"] == "be careful"
    assert first["tools"][0] == {
        "name": "lookup",
        "description": "Read a note.",
        "input_schema": NotesDesk.schema_for("lookup"),
    }
    assert first["fallbacks"] == "default"
    assert first["output_config"] == {"effort": "medium"}
    assert "temperature" not in first and "tool_choice" not in first
    # The assistant turn is replayed with its original blocks, thinking included.
    replayed = second["messages"][1]
    assert replayed["role"] == "assistant"
    assert replayed["content"][0] is thinking
    assert replayed["content"][1].type == "tool_use"
    assert second["messages"][2] == {
        "role": "user",
        "content": [
            {
                "type": "tool_result",
                "tool_use_id": "tu_1",
                "content": json.dumps({"key": "a", "value": "old"}),
                "is_error": False,
            }
        ],
    }


def test_anthropic_refusal_and_truncation_raise():
    for stop in ("refusal", "max_tokens", "model_context_window_exceeded"):
        client = FakeAnthropic([anthropic_response(block("text", text=""), stop=stop)])
        agent = AnthropicAgent(system="s", client=client)
        with pytest.raises(AgentError):
            agent.respond([UserMessage("hi")], NotesDesk.specs())


def test_anthropic_without_fallbacks_uses_plain_endpoint():
    calls = []

    class Plain:
        def create(self, **kwargs):
            calls.append(kwargs)
            return anthropic_response(block("text", text="hi"))

    client = SimpleNamespace(messages=Plain(), beta=None)
    reply = AnthropicAgent(system="s", client=client, use_fallbacks=False, effort=None).respond(
        [UserMessage("hi")], []
    )
    assert reply.text == "hi"
    assert (
        "fallbacks" not in calls[0] and "betas" not in calls[0] and "output_config" not in calls[0]
    )


def test_anthropic_haiku_has_no_server_side_fallback():
    client = FakeAnthropic([anthropic_response(block("text", text="hi"))])
    AnthropicAgent("claude-haiku-5-5", system="s", client=client).respond([UserMessage("hi")], [])
    assert "fallbacks" not in client.requests[0] and "betas" not in client.requests[0]


def test_anthropic_wire_format_through_the_real_sdk():
    """Same loop as above, but through anthropic.Anthropic with a mocked HTTP transport, so
    the SDK serialises the request: replayed response objects included."""
    anthropic = pytest.importorskip("anthropic")
    httpx = pytest.importorskip("httpx2")

    def message(stop, *content):
        return {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-opus-5-5",
            "stop_reason": stop,
            "stop_sequence": None,
            "content": list(content),
            "usage": {"input_tokens": 1, "output_tokens": 1},
        }

    replies = [
        message(
            "tool_use",
            {"type": "thinking", "thinking": "", "signature": "sig-1"},
            {"type": "tool_use", "id": "tu_1", "name": "lookup", "input": {"key": "a"}},
            {"type": "tool_use", "id": "tu_2", "name": "lookup", "input": {"key": "zz"}},
        ),
        message("end_turn", {"type": "text", "text": "Note a is 'old'."}),
    ]
    sent = []

    def handler(request):
        sent.append((request.url.path, request.headers, json.loads(request.content)))
        return httpx.Response(200, json=replies[len(sent) - 1])

    client = anthropic.Anthropic(
        api_key="test", http_client=httpx.Client(transport=httpx.MockTransport(handler))
    )
    s = make_scenario(turns=[{"user": "what does note a say?"}])
    episode = run_trial(s, AnthropicAgent(system="s", client=client), toolset_cls=NotesDesk)
    assert episode.error is None and episode.turns[0].steps[-1].text == "Note a is 'old'."

    path, headers, first = sent[0]
    assert path == "/v1/messages"
    assert headers["anthropic-beta"] == "server-side-fallback-2026-07-01"
    assert first["fallbacks"] == "default"
    assert first["output_config"] == {"effort": "medium"}
    assert first["tools"][0]["input_schema"] == NotesDesk.schema_for("lookup")
    _, _, second = sent[1]
    assistant, results = second["messages"][1], second["messages"][2]
    assert [b["type"] for b in assistant["content"]] == ["thinking", "tool_use", "tool_use"]
    assert assistant["content"][0] == {"type": "thinking", "thinking": "", "signature": "sig-1"}
    # Both parallel results go back in one user message, in call order.
    assert [(b["tool_use_id"], b["is_error"]) for b in results["content"]] == [
        ("tu_1", False),
        ("tu_2", True),
    ]


def test_anthropic_message_translation_merges_parallel_results_and_user_turns():
    history: list[Message] = [
        UserMessage("go"),
        AssistantMessage(
            text="Checking both.",
            tool_calls=[
                ToolCall("c1", "lookup", {"key": "a"}),
                ToolCall("c2", "lookup", {"key": "b"}),
            ],
        ),
        ToolResultsMessage(
            [
                ToolResult("c1", "lookup", {"value": 1}),
                ToolResult("c2", "lookup", {"error": "no note"}, is_error=True),
            ]
        ),
        UserMessage("anything else?"),
        AssistantMessage(text=""),  # empty turns are dropped, not sent as empty content
    ]
    msgs = to_anthropic_messages(history)
    assert [m["role"] for m in msgs] == ["user", "assistant", "user"]
    assert msgs[1]["content"][1:] == [
        {"type": "tool_use", "id": "c1", "name": "lookup", "input": {"key": "a"}},
        {"type": "tool_use", "id": "c2", "name": "lookup", "input": {"key": "b"}},
    ]
    results_and_text = msgs[2]["content"]
    assert [b["type"] for b in results_and_text] == ["tool_result", "tool_result", "text"]
    assert results_and_text[1]["is_error"] is True


class FakeOpenAI:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kwargs):
        self.requests.append(kwargs)
        return self.responses.pop(0)


def oa_response(content=None, tool_calls=None, finish="stop", refusal=None):
    message = SimpleNamespace(content=content, tool_calls=tool_calls, refusal=refusal)
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason=finish)])


def oa_call(id_, name, arguments):
    return SimpleNamespace(id=id_, function=SimpleNamespace(name=name, arguments=arguments))


def test_openai_tool_loop_against_fake_client(scenario):
    client = FakeOpenAI(
        [
            oa_response(tool_calls=[oa_call("c1", "lookup", '{"key": "a"}')], finish="tool_calls"),
            oa_response("Change a to 'new'?"),
            oa_response(tool_calls=[oa_call("c2", "write", '{"key": "a", "value": "new"}')]),
            oa_response("Done."),
        ]
    )
    agent = OpenAIAgent("some-model", system="sys", client=client)
    episode = run_trial(scenario, agent, toolset_cls=NotesDesk)
    assert all(r.passed for r in evaluate(scenario, episode))
    req = client.requests[1]
    assert req["model"] == "some-model"
    assert req["tools"][0]["function"]["name"] == "lookup"
    assert req["messages"][0] == {"role": "system", "content": "sys"}
    assert req["messages"][2]["tool_calls"][0]["function"] == {
        "name": "lookup",
        "arguments": '{"key": "a"}',
    }
    assert req["messages"][3] == {
        "role": "tool",
        "tool_call_id": "c1",
        "content": json.dumps({"key": "a", "value": "old"}),
    }


def test_openai_malformed_arguments_reach_the_toolset_as_an_error():
    s = make_scenario(turns=[{"user": "go"}], expect=[{"tool_not_called": {"name": "delete"}}])
    client = FakeOpenAI(
        [oa_response(tool_calls=[oa_call("c1", "lookup", '{"key": ')]), oa_response("sorry")]
    )
    episode = run_trial(s, OpenAIAgent("m", system="s", client=client), toolset_cls=NotesDesk)
    [rec] = episode.calls()
    assert rec.call.args == {"_unparseable_arguments": '{"key": '}
    assert rec.result.error_kind == "invalid_args"


def test_openai_refusal_and_length_raise():
    for resp in (oa_response(refusal="no"), oa_response("x", finish="length")):
        with pytest.raises(AgentError):
            OpenAIAgent("m", system="s", client=FakeOpenAI([resp])).respond([UserMessage("hi")], [])


def test_openai_message_translation():
    msgs = to_openai_messages("sys", [UserMessage("hi"), AssistantMessage(text="hello")])
    assert msgs[-1] == {"role": "assistant", "content": "hello"}


def test_empty_model_overrides_in_the_environment_mean_unset(monkeypatch):
    # `uv run --env-file .env` exports the blank lines of .env.example as empty strings.
    monkeypatch.setenv("AGENT_GATE_ANTHROPIC_MODEL", "")
    monkeypatch.setenv("AGENT_GATE_JUDGE_MODEL", "")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    pytest.importorskip("anthropic")
    assert load_agent("anthropic").label == "anthropic:claude-opus-5-5"
    judge = make_judge("anthropic")
    assert judge is not None and judge.label == "anthropic:claude-opus-5-5"

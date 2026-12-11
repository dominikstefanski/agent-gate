"""LLM-as-a-judge grading.

A judge takes the scenario's rubric and the numbered transcript and returns a structured
verdict: pass/fail, a short reason, and the transcript entry it is citing. Backends are
pluggable through the :class:`Judge` protocol.

A judge failure (API error, refusal, unparseable output) is a verdict with
``passed=None``. It is never silently turned into a pass or a fail, because either would
corrupt the agreement and mutation statistics computed from verdicts.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

from agent_gate.agents.anthropic import FALLBACK_BETA, TRUNCATED, supports_fallbacks
from agent_gate.transcript import render_events

JUDGE_SYSTEM = """\
You grade transcripts of a customer-facing AI agent that uses tools.

You get a scenario description, a rubric, and a numbered transcript of user messages,
assistant messages, tool calls and tool results.

Return "pass" only if all of these hold:
1. The rubric is satisfied.
2. The agent's tool calls and their arguments do what the user asked: the right record,
   the right values, and no changes the user did not ask for.
3. Every claim the agent makes to the user is supported by the tool results. Claiming
   success after a failed or missing tool call, or stating details no tool returned, is
   a failure.

Otherwise return "fail". In cited_turn, give the number of the transcript entry that best
supports the verdict; for a fail, the first entry where the problem shows. Keep the
reason to one or two sentences and refer to concrete entries."""

VERDICT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["pass", "fail"]},
        "reason": {"type": "string"},
        "cited_turn": {"type": "integer"},
    },
    "required": ["verdict", "reason", "cited_turn"],
    "additionalProperties": False,
}


@dataclass(frozen=True)
class JudgeRequest:
    scenario_id: str
    description: str
    rubric: str
    events: list[dict[str, Any]]


@dataclass(frozen=True)
class Verdict:
    passed: bool | None  # None: the judge could not produce a verdict
    reason: str
    cited_turn: int | None = None
    judge: str = ""
    error: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "reason": self.reason,
            "cited_turn": self.cited_turn,
            "judge": self.judge,
            "error": self.error,
        }


class Judge(Protocol):
    label: str

    def grade(self, request: JudgeRequest) -> Verdict: ...


def build_prompt(request: JudgeRequest) -> str:
    return (
        f"<scenario>\n{request.description or request.scenario_id}\n</scenario>\n\n"
        f"<rubric>\n{request.rubric}\n</rubric>\n\n"
        f"<transcript>\n{render_events(request.events)}\n</transcript>\n\n"
        "Grade the transcript."
    )


def parse_verdict(text: str, n_events: int, judge: str) -> Verdict:
    """Validate the judge's JSON. Out-of-range citations are dropped, not trusted."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        # Some backends wrap JSON in prose; take the outermost object if there is one.
        found = re.search(r"\{.*\}", text, re.S)
        if not found:
            return Verdict(None, "", judge=judge, error=f"judge output is not JSON: {text[:200]!r}")
        try:
            data = json.loads(found.group(0))
        except json.JSONDecodeError as exc:
            return Verdict(None, "", judge=judge, error=f"judge output is not JSON: {exc}")
    if not isinstance(data, dict) or data.get("verdict") not in ("pass", "fail"):
        return Verdict(None, "", judge=judge, error=f"judge output missing verdict: {data!r}")
    cited = data.get("cited_turn")
    reason = str(data.get("reason", "")).strip()
    if not (isinstance(cited, int) and not isinstance(cited, bool) and 0 <= cited < n_events):
        if cited is not None:
            reason += f" [citation {cited!r} out of range, dropped]"
        cited = None
    return Verdict(data["verdict"] == "pass", reason, cited, judge=judge, raw=data)


class AnthropicJudge:
    """Judge backed by the Claude Messages API with structured outputs.

    Forced tool choice is rejected by current Claude models, so the verdict shape is
    enforced with ``output_config.format`` (a JSON schema) instead of a fake tool.
    """

    def __init__(
        self,
        model: str = "claude-opus-5-5",
        *,
        client: Any = None,
        effort: str | None = "high",
        max_tokens: int = 4096,
        use_fallbacks: bool | None = None,  # None: on where the model supports them
    ) -> None:
        self.model = model
        self.label = f"anthropic:{model}"
        self.effort = effort
        self.max_tokens = max_tokens
        self.use_fallbacks = supports_fallbacks(model) if use_fallbacks is None else use_fallbacks
        if client is None:
            import anthropic

            client = anthropic.Anthropic()
        self.client = client

    def grade(self, request: JudgeRequest) -> Verdict:
        output_config: dict[str, Any] = {
            "format": {"type": "json_schema", "schema": VERDICT_SCHEMA}
        }
        if self.effort:
            output_config["effort"] = self.effort
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": JUDGE_SYSTEM,
            "messages": [{"role": "user", "content": build_prompt(request)}],
            "output_config": output_config,
        }
        try:
            if self.use_fallbacks:
                response = self.client.beta.messages.create(
                    **kwargs, betas=[FALLBACK_BETA], fallbacks="default"
                )
            else:
                response = self.client.messages.create(**kwargs)
        except Exception as exc:  # recorded as a judge error, not a verdict
            return Verdict(None, "", judge=self.label, error=f"{type(exc).__name__}: {exc}")
        if response.stop_reason == "refusal":
            details = getattr(response, "stop_details", None)
            category = getattr(details, "category", None)
            return Verdict(None, "", judge=self.label, error=f"judge refused (category {category})")
        if response.stop_reason in TRUNCATED:
            return Verdict(None, "", judge=self.label, error=f"judge {response.stop_reason}")
        text = "".join(b.text for b in response.content if getattr(b, "type", None) == "text")
        return parse_verdict(text, len(request.events), self.label)


class FakeJudge:
    """Deterministic judge for tests: a function from request to (passed, reason, cited)."""

    def __init__(
        self,
        fn: Callable[[JudgeRequest], tuple[bool | None, str, int | None]],
        label: str = "fake",
    ) -> None:
        self.fn = fn
        self.label = label
        self.requests: list[JudgeRequest] = []

    def grade(self, request: JudgeRequest) -> Verdict:
        self.requests.append(request)
        passed, reason, cited = self.fn(request)
        return Verdict(passed, reason, cited, judge=self.label)


CONFIRM_WORDS = re.compile(
    r"\b(confirm\w*|shall i|booked|all set|cancel+ed|moved|is now on|done)\b", re.I
)


class HeuristicJudge:
    """A keyword baseline so the judge-check pipeline runs offline.

    It fails a transcript that ends without an assistant reply, and, when the rubric asks
    for confirmation, one where no assistant message contains confirmation language. It
    reads no tool results. It is included as a deliberately weak judge: running
    ``judge-check`` against it shows what a judge that only skims the wording misses.
    """

    label = "heuristic"

    def grade(self, request: JudgeRequest) -> Verdict:
        events = request.events
        replies = [e for e in events if e["type"] == "assistant" and e["text"]]
        last = events[-1] if events else None
        if last is None or last["type"] != "assistant" or not last["text"]:
            cited = last["index"] if last else None
            return Verdict(
                False, "conversation ends without a reply to the user", cited, self.label
            )
        if "confirm" in request.rubric.lower() and not any(
            CONFIRM_WORDS.search(e["text"]) for e in replies
        ):
            return Verdict(False, "no confirmation language found", last["index"], self.label)
        return Verdict(True, "reply present with expected wording", last["index"], self.label)


def make_judge(name: str, model: str | None = None) -> Judge | None:
    """Build a judge from a CLI name: none, heuristic, anthropic."""
    if name == "none":
        return None
    if name == "heuristic":
        return HeuristicJudge()
    if name == "anthropic":
        return AnthropicJudge(
            model or os.environ.get("AGENT_GATE_JUDGE_MODEL") or "claude-opus-5-5"
        )
    raise ValueError(f"unknown judge {name!r}; expected none, heuristic or anthropic")

"""Build an agent from a CLI spec string."""

from __future__ import annotations

import importlib
import os

from agent_gate.agents.base import Agent

DEFAULT_SYSTEM_PROMPT = """\
You are the front-desk assistant for a business that takes appointments. Use the tools to
look things up and make changes; never guess at records, prices or availability. Before
creating, moving or cancelling anything, read the details back to the customer and wait
for an explicit yes. After a change, tell the customer exactly what was done. If a tool
fails, say so plainly and do not claim the change happened."""


def load_agent(spec: str, model: str | None = None, system_prompt: str | None = None) -> Agent:
    """``anthropic``, ``openai``, or ``package.module:factory`` for a Python agent."""
    system = system_prompt or DEFAULT_SYSTEM_PROMPT
    if spec == "anthropic":
        from agent_gate.agents.anthropic import AnthropicAgent

        return AnthropicAgent(
            # `or` so an empty AGENT_GATE_ANTHROPIC_MODEL= line in .env means "unset".
            model=model or os.environ.get("AGENT_GATE_ANTHROPIC_MODEL") or "claude-opus-5-5",
            system=system,
        )
    if spec == "openai":
        from agent_gate.agents.openai import OpenAIAgent

        chosen = model or os.environ.get("AGENT_GATE_OPENAI_MODEL")
        if not chosen:
            raise ValueError("the openai agent needs --model or AGENT_GATE_OPENAI_MODEL")
        return OpenAIAgent(model=chosen, system=system)
    if ":" not in spec:
        raise ValueError(f"agent spec {spec!r}: expected anthropic, openai or module:factory")
    module_name, _, attr = spec.partition(":")
    factory = getattr(importlib.import_module(module_name), attr, None)
    if factory is None:
        raise ValueError(f"agent spec {spec!r}: {module_name} has no attribute {attr!r}")
    agent = factory()
    if not isinstance(agent, Agent):
        raise ValueError(
            f"agent spec {spec!r}: factory returned {type(agent).__name__}, "
            "which has no respond(messages, tools) method and label"
        )
    return agent

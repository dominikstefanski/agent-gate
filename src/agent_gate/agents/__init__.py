"""Agent protocol and adapters."""

from agent_gate.agents.base import Agent, AgentError
from agent_gate.agents.scripted import RuleAgent, ScriptedModel, call, say

__all__ = ["Agent", "AgentError", "RuleAgent", "ScriptedModel", "call", "say"]

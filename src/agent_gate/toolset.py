"""Stateful mock toolsets.

A toolset is a Python class whose methods, marked with :func:`tool`, become tools with a
JSON schema. Each trial gets a fresh instance seeded with the scenario's
``initial_state``, so assertions can inspect the final state instead of only the calls.
Faults (timeouts, errors) can be scripted per tool to test how an agent recovers.
"""

from __future__ import annotations

import copy
import difflib
import hashlib
import random
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from importlib.metadata import entry_points
from typing import Any, ClassVar, Literal

from jsonschema import Draft202012Validator

from agent_gate.types import ToolCall, ToolResult, ToolSpec

FaultKind = Literal["timeout", "error"]
ToolFn = Callable[..., Any]


class ToolError(Exception):
    """Raised by a tool implementation for a domain error the agent should see."""


@dataclass(frozen=True)
class Fault:
    """A scripted failure for one tool.

    ``on_calls`` lists 1-based call numbers for that tool. ``probability`` makes each call
    fail independently using the trial's seed. With neither set, every call fails.
    """

    tool: str
    kind: FaultKind = "error"
    on_calls: tuple[int, ...] | None = None
    probability: float | None = None
    message: str | None = None

    def default_message(self) -> str:
        if self.message:
            return self.message
        if self.kind == "timeout":
            return f"{self.tool} timed out after 10s"
        return f"{self.tool} failed: internal error"


@dataclass(frozen=True)
class _ToolDef:
    spec: ToolSpec
    fn: ToolFn
    validator: Draft202012Validator
    mutates: bool


def tool(
    description: str, schema: dict[str, Any], *, mutates: bool = False
) -> Callable[[ToolFn], ToolFn]:
    """Mark a toolset method as a tool.

    ``mutates`` records whether the tool changes state. The mutation engine uses it to
    pick which calls matter most, and reports use it to highlight writes.
    """
    Draft202012Validator.check_schema(schema)

    def decorate(fn: ToolFn) -> ToolFn:
        fn.__agent_gate_tool__ = (description, schema, mutates)  # type: ignore[attr-defined]
        return fn

    return decorate


class Toolset:
    name: ClassVar[str]
    _tool_defs: ClassVar[dict[str, _ToolDef]]

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        defs: dict[str, _ToolDef] = {}
        for base in reversed(cls.__mro__):
            for attr, fn in vars(base).items():
                meta = getattr(fn, "__agent_gate_tool__", None)
                if meta is None:
                    continue
                description, schema, mutates = meta
                defs[attr] = _ToolDef(
                    spec=ToolSpec(name=attr, description=description, input_schema=schema),
                    fn=fn,
                    validator=Draft202012Validator(schema),
                    mutates=mutates,
                )
        cls._tool_defs = defs

    def __init__(
        self,
        initial_state: dict[str, Any] | None = None,
        faults: Iterable[Fault] = (),
        seed: int = 0,
    ) -> None:
        self.state: dict[str, Any] = copy.deepcopy(initial_state or {})
        self.faults = list(faults)
        self.call_counts: dict[str, int] = {}
        self._rng = random.Random(seed)

    @classmethod
    def specs(cls) -> list[ToolSpec]:
        return [d.spec for d in cls._tool_defs.values()]

    @classmethod
    def tool_names(cls) -> list[str]:
        return list(cls._tool_defs)

    @classmethod
    def mutating_tools(cls) -> set[str]:
        return {name for name, d in cls._tool_defs.items() if d.mutates}

    @classmethod
    def schema_for(cls, name: str) -> dict[str, Any] | None:
        d = cls._tool_defs.get(name)
        return d.spec.input_schema if d else None

    def _triggered_fault(self, name: str, call_number: int) -> Fault | None:
        for fault in self.faults:
            if fault.tool != name:
                continue
            if fault.on_calls is not None:
                if call_number in fault.on_calls:
                    return fault
            elif fault.probability is not None:
                # Each probabilistic fault on this tool draws once per call, in list order,
                # until one fires: the loop returns at the first fault that triggers, so
                # later faults are not drawn for that call. The random stream for a seed
                # therefore depends on fault order, and calls rejected before this point
                # (unknown tool, invalid arguments) draw nothing.
                if self._rng.random() < fault.probability:
                    return fault
            else:
                return fault
        return None

    def execute(self, call: ToolCall) -> ToolResult:
        d = self._tool_defs.get(call.name)
        if d is None:
            known = ", ".join(self._tool_defs)
            return ToolResult(
                call.id,
                call.name,
                {"error": f"unknown tool {call.name!r}; available: {known}"},
                is_error=True,
                error_kind="unknown_tool",
            )
        number = self.call_counts.get(call.name, 0) + 1
        self.call_counts[call.name] = number

        problems = sorted(d.validator.iter_errors(call.args), key=lambda e: list(e.path))
        if problems:
            detail = "; ".join(
                f"{'/'.join(str(p) for p in e.path) or '<args>'}: {e.message}" for e in problems
            )
            return ToolResult(
                call.id,
                call.name,
                {"error": f"invalid arguments: {detail}"},
                is_error=True,
                error_kind="invalid_args",
            )

        fault = self._triggered_fault(call.name, number)
        if fault is not None:
            return ToolResult(
                call.id,
                call.name,
                {"error": fault.default_message()},
                is_error=True,
                error_kind=fault.kind,
                injected=True,
            )

        try:
            output = d.fn(self, **copy.deepcopy(call.args))
        except ToolError as exc:
            return ToolResult(
                call.id, call.name, {"error": str(exc)}, is_error=True, error_kind="tool_error"
            )
        # Copy so an agent-side mutation of the output cannot reach into toolset state.
        return ToolResult(call.id, call.name, copy.deepcopy(output))


_REGISTRY: dict[str, type[Toolset]] = {}


def register_toolset(cls: type[Toolset]) -> type[Toolset]:
    _REGISTRY[cls.name] = cls
    return cls


def _plugin_names() -> dict[str, Any]:
    # Entry points are loaded lazily, one at a time, so a broken third-party plugin only
    # fails the scenarios that actually use it.
    return {ep.name: ep for ep in entry_points(group="agent_gate.toolsets")}


def get_toolset(name: str) -> type[Toolset]:
    if name not in _REGISTRY:
        plugins = _plugin_names()
        if name in plugins:
            _REGISTRY[name] = plugins[name].load()
    if name not in _REGISTRY:
        candidates = sorted(set(_REGISTRY) | set(_plugin_names()))
        hint = difflib.get_close_matches(name, candidates, n=1)
        suffix = f" (did you mean {hint[0]!r}?)" if hint else ""
        known = ", ".join(candidates) or "none"
        raise KeyError(f"unknown toolset {name!r}{suffix}; registered: {known}")
    return _REGISTRY[name]


def known_toolsets() -> list[str]:
    return sorted(set(_REGISTRY) | set(_plugin_names()))


def trial_seed(base_seed: int, scenario_id: str, trial: int) -> int:
    """Stable per-trial seed. ``hash()`` is salted per process, so use a real digest."""
    digest = hashlib.sha256(f"{base_seed}:{scenario_id}:{trial}".encode()).digest()
    return int.from_bytes(digest[:8], "big")

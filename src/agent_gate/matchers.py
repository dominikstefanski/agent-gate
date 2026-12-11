"""Structural matching of tool arguments and state values.

Expected values are plain JSON, optionally containing matcher objects such as
``{"$regex": "^2027-01-07"}``. A matcher object is a mapping with exactly one key that
starts with ``$``. Matching returns a list of :class:`Mismatch` records rather than a
bool, so failure messages can point at the exact path that differed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Literal

MatchMode = Literal["subset", "exact"]

JSON_TYPES = ("string", "integer", "number", "boolean", "array", "object", "null")
OPERATORS = ("$regex", "$any", "$type", "$contains", "$one_of")


class _Missing:
    def __repr__(self) -> str:
        return "<missing>"


MISSING: Any = _Missing()


@dataclass(frozen=True)
class Mismatch:
    path: str
    expected: Any
    actual: Any
    reason: str

    def render(self) -> str:
        return f"{self.path}: {self.reason}"


def is_matcher(value: Any) -> bool:
    return (
        isinstance(value, dict)
        and len(value) == 1
        and isinstance(next(iter(value)), str)
        and next(iter(value)).startswith("$")
    )


def json_type(value: Any) -> str:
    # bool is checked first because bool is a subclass of int in Python.
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return type(value).__name__


def _type_matches(name: str, value: Any) -> bool:
    actual = json_type(value)
    if name == "number":
        return actual in ("integer", "number")
    return actual == name


def _scalar_equal(expected: Any, actual: Any) -> bool:
    # Python treats True == 1; JSON does not, and an agent sending true for a count is a bug.
    if isinstance(expected, bool) or isinstance(actual, bool):
        return type(expected) is type(actual) and expected == actual
    return bool(expected == actual)


def describe(expected: Any) -> str:
    """Render an expected value (possibly containing matchers) for a failure message."""
    if is_matcher(expected):
        op, arg = next(iter(expected.items()))
        if op == "$any":
            return "<any value>"
        if op == "$regex":
            return f"<string matching /{arg}/>"
        if op == "$type":
            return f"<any {arg}>"
        if op == "$contains":
            return f"<containing {arg!r}>"
        if op == "$one_of":
            return f"<one of {arg!r}>"
    if isinstance(expected, dict):
        inner = ", ".join(f"{k}={describe(v)}" for k, v in expected.items())
        return "{" + inner + "}"
    if isinstance(expected, list):
        return "[" + ", ".join(describe(v) for v in expected) + "]"
    return repr(expected)


def _match_operator(op: str, arg: Any, actual: Any, path: str) -> list[Mismatch]:
    expected = {op: arg}
    if actual is MISSING:
        return [Mismatch(path, expected, actual, f"missing, expected {describe(expected)}")]
    ok: bool
    if op == "$any":
        ok = True
    elif op == "$regex":
        ok = isinstance(actual, str) and re.search(arg, actual) is not None
    elif op == "$type":
        ok = _type_matches(arg, actual)
    elif op == "$contains":
        if isinstance(actual, str):
            ok = isinstance(arg, str) and arg in actual
        elif isinstance(actual, list):
            ok = any(not match(arg, item, "subset") for item in actual)
        else:
            ok = False
    elif op == "$one_of":
        ok = any(not match(option, actual, "exact") for option in arg)
    else:  # pragma: no cover - rejected by validate_expected
        raise ValueError(f"unknown matcher {op}")
    if ok:
        return []
    return [Mismatch(path, expected, actual, f"expected {describe(expected)}, got {actual!r}")]


def match(expected: Any, actual: Any, mode: MatchMode = "subset", path: str = "") -> list[Mismatch]:
    """Compare ``actual`` against ``expected``; an empty list means it matched.

    In ``subset`` mode, objects may carry keys the expectation does not mention (at any
    depth). In ``exact`` mode extra keys are mismatches. Arrays always compare element by
    element with equal length, because order usually carries meaning in tool arguments.
    """
    if is_matcher(expected):
        op, arg = next(iter(expected.items()))
        return _match_operator(op, arg, actual, path or "<root>")

    where = path or "<root>"
    if actual is MISSING:
        return [Mismatch(where, expected, actual, f"missing, expected {describe(expected)}")]

    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            return [Mismatch(where, expected, actual, f"expected an object, got {actual!r}")]
        out: list[Mismatch] = []
        for key, sub in expected.items():
            out.extend(match(sub, actual.get(key, MISSING), mode, f"{path}.{key}" if path else key))
        if mode == "exact":
            for key in actual.keys() - expected.keys():
                sub_path = f"{path}.{key}" if path else key
                out.append(
                    Mismatch(
                        sub_path, MISSING, actual[key], f"unexpected key (value {actual[key]!r})"
                    )
                )
        return out

    if isinstance(expected, list):
        if not isinstance(actual, list):
            return [Mismatch(where, expected, actual, f"expected an array, got {actual!r}")]
        if len(expected) != len(actual):
            return [
                Mismatch(
                    where,
                    expected,
                    actual,
                    f"expected {len(expected)} items, got {len(actual)}: {actual!r}",
                )
            ]
        out = []
        for i, (e, a) in enumerate(zip(expected, actual, strict=True)):
            out.extend(match(e, a, mode, f"{path}[{i}]"))
        return out

    if _scalar_equal(expected, actual):
        return []
    return [Mismatch(where, expected, actual, f"expected {expected!r}, got {actual!r}")]


def validate_expected(expected: Any, path: str) -> list[str]:
    """Return human-readable problems with matcher syntax inside ``expected``."""
    errors: list[str] = []
    if isinstance(expected, dict):
        dollar_keys = [k for k in expected if isinstance(k, str) and k.startswith("$")]
        if dollar_keys and len(expected) != 1:
            errors.append(
                f"{path}: a matcher object must have exactly one key, got {sorted(expected)}"
            )
            return errors
        if dollar_keys:
            op, arg = next(iter(expected.items()))
            if op not in OPERATORS:
                errors.append(f"{path}: unknown matcher {op!r} (known: {', '.join(OPERATORS)})")
            elif op == "$regex":
                if not isinstance(arg, str):
                    errors.append(f"{path}.$regex: expected a string pattern, got {arg!r}")
                else:
                    try:
                        re.compile(arg)
                    except re.error as exc:
                        errors.append(f"{path}.$regex: invalid regular expression: {exc}")
            elif op == "$type" and arg not in JSON_TYPES:
                errors.append(
                    f"{path}.$type: unknown type {arg!r} (known: {', '.join(JSON_TYPES)})"
                )
            elif op == "$any" and arg is not True:
                errors.append(f"{path}.$any: write `$any: true`")
            elif op == "$one_of":
                if not (isinstance(arg, list) and arg):
                    errors.append(f"{path}.$one_of: expected a non-empty list")
                else:
                    for i, option in enumerate(arg):
                        errors.extend(validate_expected(option, f"{path}.$one_of[{i}]"))
            elif op == "$contains":
                errors.extend(validate_expected(arg, f"{path}.$contains"))
            return errors
        for key, sub in expected.items():
            errors.extend(validate_expected(sub, f"{path}.{key}"))
    elif isinstance(expected, list):
        for i, sub in enumerate(expected):
            errors.extend(validate_expected(sub, f"{path}[{i}]"))
    return errors

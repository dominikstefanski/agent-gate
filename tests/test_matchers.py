import pytest

from agent_gate.matchers import describe, match, validate_expected


def paths(mismatches):
    return [m.path for m in mismatches]


def test_subset_ignores_extra_keys_but_exact_reports_them():
    actual = {"appointment_id": "A1", "slot": "2027-01-07T15:00", "note": "hi"}
    assert match({"appointment_id": "A1"}, actual, "subset") == []
    extra = match({"appointment_id": "A1", "slot": "2027-01-07T15:00"}, actual, "exact", "args")
    assert paths(extra) == ["args.note"]
    assert "unexpected key" in extra[0].reason


def test_mismatch_reports_nested_path_and_values():
    [m] = match({"a": {"b": [1, 2]}}, {"a": {"b": [1, 3]}}, "subset", "args")
    assert m.path == "args.a.b[1]"
    assert m.render() == "args.a.b[1]: expected 2, got 3"


def test_missing_key_is_a_mismatch():
    [m] = match({"slot": "x"}, {}, "subset", "args")
    assert m.path == "args.slot"
    assert "missing" in m.reason


def test_bool_is_not_equal_to_int():
    assert match(1, True) != []
    assert match(True, True) == []
    assert match(1, 1.0) == []  # same JSON number


@pytest.mark.parametrize(
    ("expected", "actual", "ok"),
    [
        ({"$regex": "^2027-01-07"}, "2027-01-07T15:00", True),
        ({"$regex": "^2027-01-07"}, "2027-01-08T15:00", False),
        ({"$regex": "x"}, 5, False),
        ({"$any": True}, None, True),
        ({"$type": "integer"}, 3, True),
        ({"$type": "integer"}, True, False),
        ({"$type": "number"}, 3, True),
        ({"$type": "string"}, 3, False),
        ({"$contains": "brake"}, "front brake pads", True),
        ({"$contains": {"id": "A1"}}, [{"id": "A2"}, {"id": "A1", "x": 1}], True),
        ({"$contains": "z"}, ["a"], False),
        ({"$one_of": ["10:00", "14:00"]}, "14:00", True),
        ({"$one_of": ["10:00", "14:00"]}, "15:00", False),
    ],
)
def test_matchers(expected, actual, ok):
    assert (match(expected, actual) == []) is ok


def test_any_does_not_accept_missing_key():
    [m] = match({"slot": {"$any": True}}, {}, "subset", "args")
    assert "missing" in m.reason


def test_matchers_nest_inside_objects():
    expected = {"slot": {"$regex": "T15:00$"}, "id": {"$type": "string"}}
    assert match(expected, {"slot": "2027-01-07T15:00", "id": "A1"}) == []
    [m] = match(expected, {"slot": "2027-01-07T16:00", "id": "A1"}, path="args")
    assert m.path == "args.slot"
    assert "/T15:00$/" in m.reason


def test_list_length_mismatch():
    [m] = match([1, 2], [1, 2, 3])
    assert "expected 2 items, got 3" in m.reason


def test_describe_renders_matchers():
    assert describe({"slot": {"$regex": "^a"}, "n": 1}) == "{slot=<string matching /^a/>, n=1}"


@pytest.mark.parametrize(
    ("expected", "fragment"),
    [
        ({"$regx": "a"}, "unknown matcher '$regx'"),
        ({"$regex": "("}, "invalid regular expression"),
        ({"$type": "str"}, "unknown type 'str'"),
        ({"$any": "yes"}, "write `$any: true`"),
        ({"$regex": "a", "other": 1}, "exactly one key"),
        ({"$one_of": []}, "non-empty list"),
    ],
)
def test_validate_expected_reports_bad_matchers(expected, fragment):
    [error] = validate_expected({"slot": expected}, "args")
    assert error.startswith("args.slot")
    assert fragment in error


def test_validate_expected_checks_matchers_nested_in_contains_and_one_of():
    # Without this, the bad regex would only surface as a re.error during a run.
    errors = validate_expected(
        {"tags": {"$contains": {"$regex": "("}}, "slot": {"$one_of": ["a", {"$typ": "string"}]}},
        "args",
    )
    assert len(errors) == 2
    assert errors[0].startswith("args.tags.$contains.$regex: invalid regular expression")
    assert errors[1].startswith("args.slot.$one_of[1]: unknown matcher '$typ'")

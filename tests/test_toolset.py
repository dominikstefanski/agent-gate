from agent_gate.toolset import Fault, get_toolset, trial_seed
from agent_gate.types import ToolCall
from tests.conftest import NotesDesk


def c(name, **args):
    return ToolCall(id="x", name=name, args=args)


def test_tools_mutate_a_private_copy_of_initial_state():
    initial = {"notes": {"a": "old"}}
    t = NotesDesk(initial)
    assert not t.execute(c("write", key="a", value="new")).is_error
    assert t.state["notes"]["a"] == "new"
    assert initial["notes"]["a"] == "old"


def test_schema_validation_returns_an_error_result():
    r = NotesDesk({}).execute(c("write", key="a"))
    assert r.is_error and r.error_kind == "invalid_args"
    assert "'value' is a required property" in r.output["error"]


def test_unknown_tool_and_tool_error():
    t = NotesDesk({})
    assert t.execute(c("nope")).error_kind == "unknown_tool"
    r = t.execute(c("lookup", key="zz"))
    assert r.error_kind == "tool_error" and "no note 'zz'" in r.output["error"]


def test_fault_on_specific_calls_leaves_state_untouched():
    t = NotesDesk({}, faults=[Fault("write", kind="timeout", on_calls=(1,))])
    first = t.execute(c("write", key="a", value="v"))
    assert first.is_error and first.injected and first.error_kind == "timeout"
    assert "a" not in t.state.get("notes", {})
    second = t.execute(c("write", key="a", value="v"))
    assert not second.is_error
    assert t.state["notes"]["a"] == "v"


def test_probabilistic_faults_are_reproducible_per_seed():
    def pattern(seed):
        t = NotesDesk({}, faults=[Fault("write", probability=0.5)], seed=seed)
        return [t.execute(c("write", key="a", value="v")).is_error for _ in range(20)]

    assert pattern(7) == pattern(7)
    assert pattern(7) != pattern(8)
    assert 0 < sum(pattern(7)) < 20


def test_trial_seed_is_stable_and_distinct():
    assert trial_seed(0, "s", 1) == trial_seed(0, "s", 1)
    assert trial_seed(0, "s", 1) != trial_seed(0, "s", 2)


def test_registry_and_specs():
    cls = get_toolset("notes")
    assert cls is NotesDesk
    assert cls.mutating_tools() == {"write", "delete"}
    assert [s.name for s in cls.specs()] == ["lookup", "write", "delete"]

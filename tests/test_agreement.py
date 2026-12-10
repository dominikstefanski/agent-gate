from pathlib import Path

import pytest

from agent_gate.judge import FakeJudge, HeuristicJudge
from agent_gate.judgecheck import format_agreement, load_labels, run_agreement

LABELS = Path(__file__).parent.parent / "examples" / "bike_shop" / "labels" / "labels.yaml"


def test_constant_judge_has_decent_accuracy_but_zero_kappa():
    # The heuristic judge passes all 30 transcripts. 70% accuracy looks fine; kappa shows
    # it is no better than always answering "pass".
    report = run_agreement(LABELS, HeuristicJudge())
    assert len(report.items) == 30
    assert report.accuracy == pytest.approx(0.7)
    assert report.kappa == pytest.approx(0.0)
    assert report.confusion()["judge_pass_human_fail"] == 9
    assert "cohen's kappa: 0.000" in format_agreement(report)


def test_judge_that_copies_code_assertions_scores_like_them():
    # Look the code verdict up from the results file to build an "oracle" judge.
    sources, _ = load_labels(LABELS)
    code = {
        (
            t["scenario_id"],
            tuple(e["text"] for e in t["transcript"] if e["type"] == "assistant"),
        ): t["code_passed"]
        for doc in sources.values()
        for t in doc["trials"]
    }

    def fn(req):
        key = (req.scenario_id, tuple(e["text"] for e in req.events if e["type"] == "assistant"))
        return code[key], "copied", None

    report = run_agreement(LABELS, FakeJudge(fn))
    assert report.accuracy == report.code_accuracy == pytest.approx(29 / 30)
    assert report.kappa == pytest.approx(report.code_kappa)


def test_judge_errors_are_excluded_from_kappa():
    report = run_agreement(LABELS, FakeJudge(lambda req: (None, "", None)))
    assert report.decided == []
    assert report.accuracy is None and report.kappa is None


def test_bad_labels_file(tmp_path):
    bad = tmp_path / "labels.yaml"
    bad.write_text("sources: {v1: missing.json}\nlabels: [{source: v9, label: maybe}]\n")
    with pytest.raises(ValueError, match=r"missing\.json not found") as info:
        load_labels(bad)
    assert "labels[0]" in str(info.value)

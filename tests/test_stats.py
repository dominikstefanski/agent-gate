import math

import pytest

from agent_gate.stats import cohen_kappa, wilson_interval


def test_wilson_matches_reference_values():
    # Reference: Wilson 95% interval for 8/10 is about (0.490, 0.943).
    ci = wilson_interval(8, 10)
    assert ci.low == pytest.approx(0.4902, abs=1e-4)
    assert ci.high == pytest.approx(0.9433, abs=1e-4)


def test_wilson_perfect_score_is_not_certain():
    ci = wilson_interval(10, 10)
    assert ci.high == 1.0
    assert ci.low == pytest.approx(0.7225, abs=1e-4)
    assert wilson_interval(0, 10).low == 0.0


def test_wilson_narrows_with_more_trials():
    assert wilson_interval(50, 50).low > wilson_interval(5, 5).low


def test_wilson_edge_cases():
    assert wilson_interval(0, 0).low == 0.0
    with pytest.raises(ValueError, match="successes"):
        wilson_interval(3, 2)
    assert wilson_interval(9, 10, 0.99).low < wilson_interval(9, 10, 0.90).low


def test_kappa_perfect_and_chance():
    assert cohen_kappa(["p", "f", "p", "f"], ["p", "f", "p", "f"]) == pytest.approx(1.0)
    # Fully inverted labels with balanced marginals give kappa = -1.
    assert cohen_kappa(["p", "f", "p", "f"], ["f", "p", "f", "p"]) == pytest.approx(-1.0)


def test_kappa_known_value():
    # Classic 2x2 example: 20 yes/yes, 5 yes/no, 10 no/yes, 15 no/no -> kappa = 0.4
    a = ["y"] * 25 + ["n"] * 25
    b = ["y"] * 20 + ["n"] * 5 + ["y"] * 10 + ["n"] * 15
    assert cohen_kappa(a, b) == pytest.approx(0.4)


def test_kappa_undefined_when_one_label_everywhere():
    assert cohen_kappa(["p", "p"], ["p", "p"]) is None
    assert cohen_kappa([], []) is None
    k = cohen_kappa(["p", "p", "f"], ["p", "p", "p"])
    assert k is not None and not math.isnan(k)

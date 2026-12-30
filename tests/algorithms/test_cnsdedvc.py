import pytest

from metamoo import CNSDEDVC, FloatVar, Problem


def test_classification_and_robustness_evaluations():
    p = Problem(FloatVar([0, 0], [1, 1]), objectives=lambda x: (x[0], 1 - x[0]))
    s = CNSDEDVC(1, 6, anchors=2, probes=4, repeats=2, theta=1e-10, seed=3)
    s.solve(p)
    assert s.high.tolist() == [True, False]
    assert s.nfe_counter == 6 + 2 * 2 * 4 * 2 + 12 * 6 + 10 * 12 * 4


def test_requires_sample_variance():
    with pytest.raises(ValueError):
        CNSDEDVC(2, 10, probes=1)

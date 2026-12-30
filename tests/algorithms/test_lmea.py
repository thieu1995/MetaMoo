import pytest

from metamoo import LMEA, FloatVar, Problem


@pytest.mark.parametrize("variation", ["ga", "de"])
def test_response_classification(variation):
    p = Problem(FloatVar([0, 0], [1, 1]), objectives=lambda x: (x[0] + x[1], 1 - x[0] + x[1]))
    m = LMEA(1, 10, samples=2, probes=6, rounds=1, variation=variation, seed=3)
    m.solve(p)
    assert list(m.positions) == [0] and m.groups == [[1]]
    assert m.nfe_counter == 10 + 24 + 30

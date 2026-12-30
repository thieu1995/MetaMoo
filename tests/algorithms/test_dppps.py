import numpy as np

from metamoo import DPPPS, TriP
from metamoo.core.benchmark import get_zdt1_problem


def test_shared_algorithm():
    assert DPPPS is TriP
    runs = [cls(2, 10, seed=123) for cls in (DPPPS, TriP)]
    for solver in runs:
        solver.solve(get_zdt1_problem())
    np.testing.assert_array_equal(runs[0].pop.get_solutions(), runs[1].pop.get_solutions())

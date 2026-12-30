import numpy as np

from metamoo import DPPPS, TriP


def test_shared_algorithm(capacity_problem):
    assert DPPPS is TriP
    runs = [cls(2, 10, seed=123) for cls in (DPPPS, TriP)]
    for solver in runs:
        solver.solve(capacity_problem)
    np.testing.assert_array_equal(runs[0].pop.get_solutions(), runs[1].pop.get_solutions())

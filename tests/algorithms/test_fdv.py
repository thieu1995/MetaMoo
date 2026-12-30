import numpy as np
import pytest

from metamoo.algorithms.fdv import FDV, FuzzyRepair
from metamoo.core.benchmark import get_zdt1_problem
from metamoo.core.prototype import Agent
from metamoo.core.repairer import BoundRepair


def test_non_unit_range():
    a, b = np.array([1.0, 2.0, 0.0]), np.array([11.0, 2.0, 1.0])
    grid = FuzzyRepair(BoundRepair(a, b), a, b, 1)
    np.testing.assert_allclose(grid.do(Agent([2.5, 3.0, 0.3])).solution, [3.0, 2.0, 0.3])


@pytest.mark.parametrize("base", list(FDV.engines))
def test_switch(base):
    solver = FDV(3, 12, rate=0.5, base=base, seed=1)
    solver.solve(get_zdt1_problem())
    assert solver.outer.repairer is solver.repairer and solver.nfe_counter > 12

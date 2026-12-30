import numpy as np
import pytest

from metamoo import MOEAD
from metamoo.algorithms.moead import aggregate
from metamoo.core.benchmark import get_zdt1_problem


def test_pbi_at_ideal_and_axis():
    x = np.array([[0.0, 0.0], [3, 4]])
    np.testing.assert_allclose(aggregate(x, np.array([1.0, 0.0]), np.zeros(2), "pbi"), [0, 23])
    w = np.array([0.25, 0.75])
    np.testing.assert_allclose(aggregate(x, w, np.zeros(2), "inverse"), [0, 12])
    np.testing.assert_allclose(aggregate(x, w, np.zeros(2), "normalized", nadir=np.array([3, 4])), [0, 0.75])


@pytest.mark.parametrize("name", ["normalized", "weighted_sum", "pbi", "inverse", "tchebycheff"])
def test_directions_and_cost_cache(name):
    solver = MOEAD(3, 4, ref_dirs=[[0, 1], [1, 0], [1, 1], [1, 1]], aggregation=name, seed=4)
    solver.solve(get_zdt1_problem())
    np.testing.assert_allclose(solver.weights.sum(axis=1), 1)
    np.testing.assert_allclose(solver.pop.get_costs(), solver.costs)
    np.testing.assert_array_equal(solver.neighbors[:, 0], np.arange(4))
    assert solver.nfe_counter == 16

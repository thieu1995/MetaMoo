import numpy as np

from metamoo import MultiObjectiveEGO
from metamoo.algorithms.multiobjectiveego import merit
from metamoo.core.benchmark import get_zdt1_problem


def test_feasibility_overrides_ideal():
    f = np.array([[0.0, 0.0], [1.0, 1.0]])
    s = merit(f, np.array([[1, -1], [-1, -1]]), np.ones(2))
    assert s[0] > s[1]
    s = merit(f, np.array([[2], [1]]), np.ones(2))
    np.testing.assert_allclose(s, [1, 0.5])


def test_one_evaluation_per_step():
    m = MultiObjectiveEGO(5, 7, steps=2, directions=2, inner=2, seed=1)
    m.solve(get_zdt1_problem())
    assert m.direction == 0 and m.nfe_counter == 12

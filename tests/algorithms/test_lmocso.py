import numpy as np

from metamoo import LMOCSO, FloatVar, Problem
from metamoo.algorithms.lmocso import accelerate


def test_velocity_difference():
    y, v = accelerate(np.array([1.0]), np.array([0.5]), np.array([4.0]), 0.5, 0.25)
    np.testing.assert_allclose(v, 1)
    np.testing.assert_allclose(y, 2.25)


def test_singleton_survives():
    m = LMOCSO(3, 7, seed=1)
    m.solve(Problem(FloatVar([0], [1]), objectives=lambda x: (1, 1)))
    assert len(m.pop.agents) == len(m.velocities) == 1
    assert m.nfe_counter == 7 + 3 * 2

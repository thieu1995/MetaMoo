import numpy as np

from metamoo import CMOCSO, FloatVar, Problem


def test_epsilon_paths():
    m = CMOCSO(10, 4)
    m.limit = m.epsilon = 4.0
    m.relax(np.ones(4), 0.1)
    assert m.epsilon == 3.8
    m.relax(np.zeros(4), 0.45)
    assert m.epsilon == 1.0
    m.relax(np.ones(4), 0.95)
    assert m.epsilon == 0.0


def test_no_feasible_point():
    m = CMOCSO(3, 7, seed=2)
    m.solve(
        Problem(FloatVar([0], [1]), objectives=lambda x: (x[0], 1 - x[0]), constraints=lambda x: (1 + x[0],))
    )
    assert m.nfe_counter == 7 + 3 * 13
    assert m.best_front and m.best_front[0].cv > 0
    assert m.velocities.shape == (7, 1)

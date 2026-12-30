import numpy as np

from metamoo.algorithms.tsti import TSTI, violation


def test_scale_by_column():
    np.testing.assert_allclose(violation(np.array([[2.0, 0, -1], [1.0, 10.0, -2]])), [1 / 3, 0.5])


def test_first_stage_duration(capacity_problem):
    m = TSTI(9, 9, epsilon=0.1, growth=2, seed=7)
    m.solve(capacity_problem)
    assert m.epsilon == 1.6 and m.nfe_counter == 90

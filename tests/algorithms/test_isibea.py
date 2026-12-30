import numpy as np

from metamoo import ISIBEA
from metamoo.core.benchmark import get_zdt1_problem


def test_integrate_preference_boxes():
    m = ISIBEA(2, 6)
    m.bonus = 2
    m.accepted = np.array([1.0, 1.0])
    m.rejected = np.array([[2.0, 0.0]])
    ref = np.array([3.0, 3.0])
    np.testing.assert_allclose(m.losses(np.array([[0.0, 0.0]]), ref), [8])
    np.testing.assert_allclose(m.losses(m.rejected, ref), 0)


def test_interaction_is_repeated():
    calls = []

    def choose(f):
        calls.append(len(f))
        return 0

    m = ISIBEA(5, 10, choose=choose, interactions=2, seed=1)
    m.solve(get_zdt1_problem())
    assert len(calls) == 1 and calls[0] > 0

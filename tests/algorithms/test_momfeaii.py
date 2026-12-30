import numpy as np

from metamoo import FloatVar, Problem
from metamoo.algorithms.momfeaii import MOMFEAII, estimate


def test_disjoint_high_dimension():
    a = np.zeros((4, 512))
    assert estimate(a, a + 1, 2, np.random.default_rng(42)) < 0.05


def test_pairwise_dimensions():
    tasks = [Problem(FloatVar([0] * d, [1] * d), objectives=lambda x: (x.sum(), x @ x)) for d in (1, 5, 3)]
    m = MOMFEAII(3, 15, tasks=tasks[1:], seed=2)
    m.solve(tasks[0])
    np.testing.assert_allclose(m.transfer, m.transfer.T)
    np.testing.assert_allclose(np.diag(m.transfer), 1)
    assert np.all((m.transfer >= 0) & (m.transfer <= 1))

import numpy as np

from metamoo import ADSAPSO
from metamoo.algorithms.adsapso import dropout
from metamoo.core.benchmark import get_zdt1_problem
from metamoo.utils.rbf import RBF


def test_dropout_and_singular_surrogate():
    x = np.array([[1, 1, 0], [1, 1, 0], [1, 0, 4], [1, 0, 4]])
    np.testing.assert_array_equal(dropout(x, 0.3), [2])
    y = x[:, [0, 2]]
    np.testing.assert_allclose(RBF().fit(x, y).predict(x), y, atol=1e-10)


def test_real_evaluation_budget():
    m = ADSAPSO(4, 12, initial=14, batch=3, inner=7, seed=1)
    m.solve(get_zdt1_problem())
    assert len(m.evaluated) == m.nfe_counter == 26
    assert len(m.active) == int(np.ceil(m.problem.n_dims / 2))
    assert all(a in m.evaluated for a in m.archive)

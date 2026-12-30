import numpy as np

from metamoo import CLIA
from metamoo.core.benchmark import get_zdt1_problem
from metamoo.utils.margin import margin


def test_margin_and_adaptation():
    x = np.array([[1.0, 0.0], [0.0, 1.0]])
    assert np.array_equal(margin(x, [True, False])(x) > 0, [True, False])
    m = CLIA(2, 14, patience=1, seed=3)
    m.solve(get_zdt1_problem())
    assert len(m.replay) >= 14
    assert m.rays.shape == (14, 2)
    np.testing.assert_allclose(m.rays.sum(1), 1)

import numpy as np

from metamoo.algorithms.slmea import SLMEA, cluster, compress
from metamoo.core.benchmark import get_zdt1_problem


def test_constant_masks():
    labels = cluster(np.zeros((4, 8), bool), 3, np.random.default_rng(1))
    np.testing.assert_allclose(compress(np.ones((4, 8)), labels), np.ones((4, 1)))


def test_grouped_inheritance():
    m = SLMEA(5, 10, start=1, groups=3, seed=7)
    m.solve(get_zdt1_problem())
    np.testing.assert_allclose(m.pop.get_solutions(), m.values * m.mask)
    assert 0.05 <= m.probability <= 0.95

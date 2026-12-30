import numpy as np

from metamoo.algorithms.hhcmmea import HHCMMEA, guidance, split
from metamoo.core.benchmark import get_zdt1_problem


def test_disjoint_supports():
    mask = np.array([[1, 0], [1, 0], [0, 1], [0, 1]], bool)
    groups = split(mask, [0, 2])
    assert len(groups) == 2
    np.testing.assert_allclose(guidance(mask[groups[0]]), [1, 0])


def test_masks_remain_aligned():
    m = HHCMMEA(4, 24, min_group=8, interval=1, probes=1, seed=9)
    m.solve(get_zdt1_problem())
    np.testing.assert_allclose(m.pop.get_solutions(), m.values * m.mask)
    assert sum(map(len, m.groups)) == 24

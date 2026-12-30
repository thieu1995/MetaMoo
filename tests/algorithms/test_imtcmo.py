import numpy as np

from metamoo.algorithms.imtcmo import IMTCMO, neighbors


def test_angular_duplicates():
    ids = neighbors(np.zeros((5, 3)), np.zeros(3))
    assert ids.shape == (5, 4) and all(i not in row for i, row in enumerate(ids))


def test_odd_groups(capacity_problem):
    m = IMTCMO(2, 7, seed=3)
    m.solve(capacity_problem)
    assert m.nfe_counter == 42 and len(m.helper.agents) == 7

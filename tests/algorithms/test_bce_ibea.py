import numpy as np

from metamoo import BCEIBEA, Agent
from metamoo.algorithms.bce_ibea import niche_distances


def test_spacing_excludes_self():
    assert niche_distances([[1.0, 1.0]])[1] == 0
    assert niche_distances([[0.0, 0.0], [3.0, 4.0]])[1] == 5
    np.testing.assert_allclose(niche_distances([[0.0], [1.0], [2.0], [3.0]])[1], 2.5)


def test_pc_reserves_diversity_and_counts(capacity_problem):
    m = BCEIBEA(3, 4, seed=12)
    m.maintain([Agent(objectives=[x, 1 - x]) for x in [0.0, 0.5, 0.5, 0.75, 1.0]])
    assert m.nondominated_count == 5
    assert len({tuple(a.objectives) for a in m.archive}) == 4
    m.solve(capacity_problem)
    assert 16 <= m.nfe_counter <= 28
    assert m.best_front is m.archive and len(m.pop.agents) == 4

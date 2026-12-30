import numpy as np

from metamoo import PBNSGA3
from metamoo.core.benchmark import get_dtlz2_problem


def test_predicted_candidates_do_not_enter_real_population():
    m = PBNSGA3(3, 10, initial=14, inner=3, seed=1)
    m.solve(get_dtlz2_problem(n_objs=4))
    assert len(m.evaluated) == m.nfe_counter
    assert 17 <= len(m.evaluated) <= 44
    assert all(a in m.evaluated for a in m.pop.agents + m.archive)
    assert len(np.unique([a.solution for a in m.evaluated], axis=0)) == m.nfe_counter


def test_restricted_reference_directions():
    m = PBNSGA3(1, 3, initial=5, inner=1, ref_dirs=np.eye(3), seed=3)
    m.solve(get_dtlz2_problem())
    np.testing.assert_allclose(m.directions, np.eye(3))

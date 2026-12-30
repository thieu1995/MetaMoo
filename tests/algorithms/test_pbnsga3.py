import numpy as np

from metamoo import PBNSGA3


def test_predicted_candidates_do_not_enter_real_population(make_service_problem):
    m = PBNSGA3(3, 10, initial=14, inner=3, seed=1)
    m.solve(make_service_problem(services=3, queues=4))
    assert len(m.evaluated) == m.nfe_counter
    assert 17 <= len(m.evaluated) <= 44
    assert all(a in m.evaluated for a in m.pop.agents + m.archive)
    assert len(np.unique([a.solution for a in m.evaluated], axis=0)) == m.nfe_counter


def test_restricted_reference_directions(make_service_problem):
    m = PBNSGA3(1, 3, initial=5, inner=1, ref_dirs=np.eye(3), seed=3)
    m.solve(make_service_problem())
    np.testing.assert_allclose(m.directions, np.eye(3))

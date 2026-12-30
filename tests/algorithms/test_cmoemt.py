from metamoo import CMOEMT


def test_small_subproblem_schedule(make_service_problem):
    m = CMOEMT(3, 7, seed=0)
    m.solve(make_service_problem())
    assert m.nfe_counter == 63
    assert len(m.decomposition.children_for_transfer) == 7
    assert len(m.helper.agents) == 7

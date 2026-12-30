from metamoo import CMOEMT
from metamoo.core.benchmark import get_dtlz2_problem


def test_small_subproblem_schedule():
    m = CMOEMT(3, 7, seed=0)
    m.solve(get_dtlz2_problem(n_objs=3))
    assert m.nfe_counter == 63
    assert len(m.decomposition.children_for_transfer) == 7
    assert len(m.helper.agents) == 7

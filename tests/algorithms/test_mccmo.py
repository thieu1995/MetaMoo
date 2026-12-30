from metamoo import MCCMO, FloatVar, Problem


def test_merge_stable_feasible():
    task = Problem(FloatVar([0], [1]), objectives=lambda x: (1, 2), constraints=lambda x: (-1, 0, -0.1))
    m = MCCMO(4, 6, seed=2)
    m.solve(task)
    assert list(m.groups) == [(0, 1, 2)]


def test_no_infeasible_merge():
    task = Problem(FloatVar([0], [1]), objectives=lambda x: (1, 2), constraints=lambda x: (1, 1))
    m = MCCMO(4, 6, seed=2, variation="de")
    m.solve(task)
    assert len(m.groups) == 2 and m.nfe_counter > 6 * 7

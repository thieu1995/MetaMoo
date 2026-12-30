from metamoo import CTSEA, FloatVar, Problem


def test_all_infeasible_transition():
    task = Problem(
        FloatVar([0.0], [1.0]), objectives=lambda x: (x[0], 1 - x[0]), constraints=lambda x: [1 + x[0]]
    )
    m = CTSEA(4, 12, seed=12)
    m.solve(task)
    assert m.pop.get_cv().min() <= m.reserve.get_cv().min()
    assert len(m.samples) > 1 and m.nfe_counter == 60

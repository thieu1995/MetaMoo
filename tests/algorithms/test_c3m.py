from metamoo import C3M, FloatVar, Problem


def test_constant_cost_stages():
    p = Problem(
        FloatVar([0], [1]), objectives=lambda x: (1, 2), constraints=lambda x: (x[0] - 0.5, 0.1 - x[0])
    )
    m = C3M(6, 8, seed=2)
    m.solve(p)
    assert m.phase == 2 and m.nfe_counter >= 8 * 8


def test_joint_immediately():
    p = Problem(FloatVar([0], [1]), objectives=lambda x: (1, 2), constraints=lambda x: (x[0] - 0.5,))
    m = C3M(2, 7, switch=0, seed=1)
    m.solve(p)
    assert m.phase == 1 and m.nfe_counter == 21

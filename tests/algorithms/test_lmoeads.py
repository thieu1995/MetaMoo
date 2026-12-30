from metamoo import LMOEADS, FloatVar, Problem


def test_guided_budget():
    m = LMOEADS(1, 8, samples=3, centers=2, seed=3)
    m.solve(Problem(FloatVar([0], [1]), objectives=lambda x: (1, 1)))
    assert 8 + 24 < m.nfe_counter <= 8 + 24 + 16 and len(m.pop.agents) == 8

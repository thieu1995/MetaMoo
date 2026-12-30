from metamoo import SSCEA, FloatVar, Problem


def test_growth_and_no_distance_variables():
    m = SSCEA(3, 9, samples=2, probes=5, seed=1)
    m.solve(Problem(FloatVar([0], [1]), objectives=lambda x: (x[0], 1 - x[0] ** 2)))
    assert m.nfe_counter == 9 + 10 + 54 and len(m.ca) == 9
    assert len(m.distance) + len(m.positions) == 1

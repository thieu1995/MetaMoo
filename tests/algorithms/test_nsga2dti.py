import numpy as np

from metamoo import NSGA2DTI, FloatVar, Problem


def test_zero_radius_and_cached_parents():
    m = NSGA2DTI(3, 8, seed=1, radius=0, samples=4)
    m.solve(Problem(FloatVar([0], [1]), objectives=lambda x: (x[0], 1 - x[0]), directions=["max", "min"]))
    np.testing.assert_allclose(m.pop.get_costs(), m.nominal.get_costs())
    assert m.nfe_counter == 4 * 8 * 5


def test_mean_of_signed_constraints():
    m = NSGA2DTI(1, 6, seed=2, radius=1, samples=10)
    m.solve(
        Problem(
            FloatVar([0], [1]), objectives=lambda x: (x[0], 1 - x[0]), constraints=lambda x: (x[0] - 0.6,)
        )
    )
    means = m.pop.get_objectives()[:, 0]
    np.testing.assert_allclose(means, 0.5, atol=0.05)
    assert not m.pop.get_cv().any()
    np.testing.assert_allclose(m.pop.get_constraints()[:, 0], means - 0.6)

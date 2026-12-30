import numpy as np

from metamoo import ParEGO
from metamoo.utils.kriging import expected_improvement


def test_expected_improvement():
    np.testing.assert_allclose(
        expected_improvement([1.0, 2.0, 3.0], [0.0, 1.0, 0.0], 2.0), [1.0, 1 / np.sqrt(2 * np.pi), 0.0]
    )


def test_elite_and_random_cap(make_service_problem):
    model = ParEGO(2, 12, initial=9, inner=3, seed=4)
    model.solve(make_service_problem(queues=2))
    assert model.nfe_counter == len(model.pop.agents) == 11
    keep = model.training_set(np.arange(80))
    assert len(np.unique(keep)) == 34
    np.testing.assert_array_equal(keep[:17], np.arange(17))
    assert keep.max() >= 34

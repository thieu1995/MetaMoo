import numpy as np

from metamoo import KRVEA
from metamoo.core.benchmark import get_dtlz2_problem
from metamoo.utils.kriging import Kriging, latin_design


def test_constant_response_and_repeated_sites():
    x = np.array([[0.0], [0.0], [0.5], [1.0]])
    y = np.column_stack((x[:, 0] ** 2, np.full(len(x), 2)))
    model = Kriging().fit(x, y)
    mean, error = model.predict(x, True)
    np.testing.assert_allclose(mean, y, atol=1e-5)
    assert np.max(error) < 1.0e-3 and np.all(error >= 0)


def test_stratified_sample():
    x = latin_design(14, np.zeros(3), np.ones(3), np.random.default_rng(1))
    assert np.all(np.sort((14 * x).astype(int), axis=0) == np.arange(14)[:, None])


def test_training_and_evaluation_sizes():
    opt = KRVEA(3, 12, initial=16, mu=3, inner=4, seed=8)
    opt.solve(get_dtlz2_problem(3, k=2))
    assert len(opt.pop.agents) == 16
    assert 19 <= opt.nfe_counter == len(opt.evaluated) <= 25
    assert len({tuple(p.solution) for p in opt.evaluated}) == opt.nfe_counter

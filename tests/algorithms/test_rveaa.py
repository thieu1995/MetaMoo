import numpy as np

from metamoo import RVEAa
from metamoo.algorithms.rveaa import regenerate
from metamoo.core.benchmark import get_dtlz2_problem


def test_only_empty_vectors_regenerate():
    v = np.eye(3)
    y = regenerate(v[:2], v, np.random.default_rng(5))
    np.testing.assert_allclose(y[:2], v[:2])
    assert not np.allclose(v[2], y[2])
    np.testing.assert_allclose(np.linalg.norm(y, axis=1), 1)


def test_final_size_and_budget():
    model = RVEAa(5, 12, seed=5)
    model.solve(get_dtlz2_problem(n_objs=3))
    assert model.vectors.shape == (24, 3)
    assert 0 < len(model.pop.agents) <= 12
    assert model.nfe_counter == 72

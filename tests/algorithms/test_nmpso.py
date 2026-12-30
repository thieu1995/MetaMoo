import numpy as np

from metamoo import NMPSO
from metamoo.algorithms.nmpso import balanced_fitness
from metamoo.core.benchmark import get_dtlz2_problem


def test_flat_density():
    rng = np.random.default_rng(4)
    for n in [1, 6]:
        assert np.isfinite(balanced_fitness(np.zeros((n, 4)), rng)).all()


def test_two_searches_and_elitism():
    m = NMPSO(2, 11, seed=4)
    m.solve(get_dtlz2_problem(n_objs=4))
    assert 33 < m.nfe_counter <= 55 and len(m.archive) <= 11
    assert all(not m.dominates(a, b) for a in m.archive for b in m.archive)

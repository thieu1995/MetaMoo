import numpy as np

from metamoo import MOEADCMA
from metamoo.core.benchmark import get_dtlz2_problem
from metamoo.utils.cma import GaussianStrategy


def test_adaptation():
    rng = np.random.default_rng(0)
    state = GaussianStrategy([1.0, 1.0], 8)
    for _ in range(20):
        x = state.sample(rng)
        state.update(x[(x * x).sum(1).argsort()])
    assert np.linalg.norm(state.mean) < 0.5 and np.linalg.eigvalsh(state.cov).min() > 0


def test_cluster_budget():
    m = MOEADCMA(2, 10, groups=2, seed=3)
    m.solve(get_dtlz2_problem(n_objs=3))
    assert len(m.strategies) == 2 and m.nfe_counter == 10 + 2 * (8 + 2 * m.batch)

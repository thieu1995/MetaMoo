import numpy as np
import pytest

from metamoo import MOEADURAW
from metamoo.algorithms.moead_uraw import random_design
from metamoo.core.benchmark import get_dtlz2_problem


def test_maximin_design_and_size():
    w = random_design(10, 3, np.random.default_rng(2), 15)
    np.testing.assert_allclose(w[:3], np.eye(3))
    np.testing.assert_allclose(w[3], 1 / 3)
    assert len(np.unique(w, axis=0)) == 10
    np.testing.assert_allclose(w.sum(axis=1), 1)
    assert random_design(2, 4, None, 5).shape == (2, 4)


@pytest.mark.parametrize("variation", ["ga", "de"])
def test_short_interval_and_frozen_end(variation):
    opt = MOEADURAW(10, 12, seed=2, candidates=24, variation=variation)
    opt.solve(get_dtlz2_problem(n_objs=3))
    assert opt.period == 1 and opt.adjustments == 8
    assert 0 < len(opt.external) <= 24 and opt.nfe_counter == 132
    assert np.isfinite(opt.weights).all()
    np.testing.assert_allclose(opt.costs, opt.pop.get_costs())

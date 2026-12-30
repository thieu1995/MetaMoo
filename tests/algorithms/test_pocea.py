import numpy as np

from metamoo import POCEA, FloatVar, Problem
from metamoo.algorithms.pocea import competition_step, relaxed_limit


def test_moving_loser_and_unchanged_winner():
    x = np.array([[0.0, 0], [1.0, 1]])
    rng = np.random.default_rng(8)
    y, v = competition_step(x, np.zeros_like(x), [0], [1], rng)
    np.testing.assert_allclose(y[1], x[1])
    assert (v[0] > 0).all() and (y[0] > v[0]).all()
    assert relaxed_limit(np.array([1.0, 3]), 0.5) == 1.5


def test_collapsed_population_and_velocity():
    task = Problem(FloatVar([0, 0], [1, 1]), objectives=lambda x: (0, 0), constraints=lambda x: [1])
    opt = POCEA(5, 12, k=4, seed=10)
    opt.solve(task)
    assert opt.nfe_counter == 42
    assert opt.velocity.shape == opt.pop.get_solutions().shape == (1, 2)

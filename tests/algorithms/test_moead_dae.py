import numpy as np
import pytest

from metamoo import MOEADDAE, FloatVar, Problem


@pytest.mark.parametrize("violation", [0.0, 1.0])
def test_stationary_escape_and_restore(violation):
    task = Problem(
        FloatVar([0, 0], [1, 1]),
        objectives=lambda x: (x[0], 1 - x[0], x[1]),
        constraints=lambda x: [violation],
    )
    opt = MOEADDAE(4, 15, check_period=1, seed=6)
    opt.solve(task)
    assert opt.phase == "recover" and opt.backup is None
    assert bool(opt.feasible_archive) == (violation == 0)
    assert opt.best_front and opt.nfe_counter == 75
    np.testing.assert_allclose(opt.costs, opt.pop.get_costs())
    assert np.isfinite(opt.epsilon)


def test_escape_saves_independent_candidates():
    task = Problem(
        FloatVar([0, 0], [1, 1]), objectives=lambda x: (x[0], 1 - x[0]), constraints=lambda x: [-1]
    )
    opt = MOEADDAE(1, 15, seed=6)
    opt.solve(task)
    assert opt.phase == "escape" and np.isinf(opt.epsilon)
    assert all(a is not b for a, b in zip(opt.backup, opt.pop.agents))

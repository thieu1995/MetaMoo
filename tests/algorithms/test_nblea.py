import pytest

from metamoo import NBLEA, FloatVar, Problem


def test_level_counts():
    m = NBLEA(2, 6, upper_dims=1, lower_steps=2, seed=4)
    p = Problem(
        FloatVar([0, 0], [1, 1]),
        objectives=lambda x: (x[0], (x[1] - x[0]) ** 2),
        constraints=lambda x: (0.3 - x[0], x[1] - 0.8),
    )
    m.solve(p)
    assert m.upper_evaluations == 12 and m.lower_evaluations == 144
    assert m.nfe_counter == 156 and m.best_front == [m.leader]


def test_require_lower_variables():
    with pytest.raises(ValueError):
        NBLEA(1, 4, upper_dims=2).solve(Problem(FloatVar([0, 0], [1, 1]), objectives=lambda x: x))

import numpy as np

from metamoo import FloatVar, Problem
from metamoo.algorithms.kts import KTS, correlation


def test_correlation_and_budget():
    f = np.arange(12.0).reshape(6, 2)
    assert correlation(f, np.zeros(6), 20) == 0
    assert correlation(f, np.arange(6.0), 20) > 0
    task = Problem(
        FloatVar([0.0, 0.0], [1.0, 1.0]),
        objectives=lambda x: (x.sum(), x @ x),
        constraints=lambda x: [1 - x.sum()],
    )
    m = KTS(3, 10, inner=2, batch=2, thresholds=(0.95, 1), seed=42)
    m.solve(task)
    assert "cooperation" in m.modes
    assert 13 <= m.nfe_counter <= 16

import numpy as np
import pytest

from metamoo import EIMEGO
from metamoo.core.benchmark import get_zdt1_problem


@pytest.mark.parametrize(
    "criterion,expected",
    [("euclidean", 0.5), ("max", 0.4), ("hypervolume", 0.3 * 0.7 + 0.4 * 0.8 + 0.3 * 0.4)],
)
def test_zero_variance_matrix(criterion, expected):
    m = EIMEGO(1, 8, criterion=criterion)
    mu = np.array([[0.0, 0.0], [1.0, 1.0]])
    values = m.score(mu, np.zeros_like(mu), np.array([[0.3, 0.4], [0.8, 0.2]]))
    np.testing.assert_allclose(values, [expected, 0])


def test_true_budget():
    m = EIMEGO(2, 12, inner=4, initial=8, seed=0)
    m.solve(get_zdt1_problem())
    assert m.nfe_counter == len(m.evaluated) == 10

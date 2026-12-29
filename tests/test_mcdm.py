import numpy as np
import pytest

from metamoo.utils import mcdm


@pytest.mark.parametrize(
    "name", ["weighted_sum", "topsis", "ahp", "promethee", "electre", "vikor", "moora", "gra"]
)
def test_direction(name):
    method = getattr(mcdm, name)
    values = np.array([[5, 1, 0], [1, 5, 0], [4, 2, 0]])
    with np.errstate(all="raise"):
        (i, row), info = method(values, is_benefit_objective=[False, True, False])
        assert i == 1 and np.array_equal(row, values[i])
        assert np.isfinite(info[0]).all()
        assert method(np.ones((3, 2)))[0][0] == 0
        assert method([[2, 2], [1, 1]])[0][0] == 1


def test_goal_programming():
    (i, _), (loss,) = mcdm.goal_programming([[2, 3], [3, 0]], [4, 1], [3, 3])
    assert i == 1 and loss == 3

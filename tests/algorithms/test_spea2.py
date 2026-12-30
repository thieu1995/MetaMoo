import numpy as np
import pytest

import metamoo as mm
from metamoo.core.benchmark import get_zdt1_problem


@pytest.mark.parametrize("size", [4, 12, 20, 50])
def test_archive_not_evaluation_budget(size):
    model = mm.SPEA2(2, 12, archive_size=size, seed=0)
    model.solve(get_zdt1_problem())
    assert len(model.pop.agents) == len(model.scores) == min(36, size)
    assert model.nfe_counter == 36
    assert all(a in model.pop.agents for a in model.best_front)


def test_k_distance_and_duplicate_truncation():
    s, d = mm.SPEA2.fitness(np.array([[0, 1], [0.5, 0.5], [0.5, 0.5], [1, 0]]))
    np.testing.assert_allclose(s, 1 / (2 + np.sqrt(0.5)))
    assert mm.SPEA2.survivors(s, d, 3) == [0, 2, 3]
    with pytest.raises(ValueError):
        mm.SPEA2(2, 8, archive_size=1)

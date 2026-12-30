import numpy as np
import pytest

from metamoo import MOPSOCD
from metamoo.core.benchmark import get_zdt1_problem
from metamoo.core.prototype import Agent


def test_tail_selection():
    m = MOPSOCD(2, 6, seed=2)
    m.update_archive([Agent(objectives=np.array([i, 10 - i])) for i in range(11)])
    assert len(m.archive) == 6
    assert {a.costs[0] for a in m.archive[:2]} == {0, 10}
    assert not m.leader_indices().any()
    with pytest.raises(ValueError):
        MOPSOCD(1, 4, tail=0)


def test_mutation_window():
    m = MOPSOCD(4, 8, seed=5)
    m.solve(get_zdt1_problem())
    m.velocities.fill(0)
    x = np.full_like(m.velocities, 0.5)
    assert np.all((m.move(x, 1) != x).sum(axis=1) == 1)
    np.testing.assert_array_equal(m.move(x, 3), x)

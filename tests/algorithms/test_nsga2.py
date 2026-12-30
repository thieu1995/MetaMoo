import numpy as np
import pytest

import metamoo as mm
from metamoo.utils.pareto import rank_agents


def test_feasible_first_and_total_violation_ties():
    pop = [
        mm.Agent(objectives=x, violations=np.array(g))
        for x, g in [
            ([0, 0], [1, -10]),
            ([2, 2], [-1, 0]),
            ([5, 4], [0.5, 0.5]),
            ([4, 4], [0, 0]),
            ([1, 1], [0.1, 0]),
        ]
    ]
    assert rank_agents(pop) == [[1], [3], [4], [0, 2]]
    assert rank_agents(pop, limit=3) == [[1], [3], [4]]
    assert mm.Optimizer.dominates(pop[1], pop[0])
    assert not mm.Optimizer.dominates(pop[0], pop[2])
    assert pop[0].copy().cv == 1


def test_scalar_and_batch_constraints_replay():
    p = mm.Problem(mm.FloatVar(0, 1), objectives=lambda x: [x[0], 1 - x[0]], constraints=lambda x: x[0] - 0.5)
    m = mm.NSGA2(5, 15, seed=12)
    m.solve(p)
    expected = m.pop.get_solutions()
    assert m.pop.get_constraints().shape == (15, 1)
    assert not m.pop.get_cv().any()
    calls = []

    def batch(x):
        calls.append(len(x))
        return x[:, 0] - 0.5

    p.constraints_batch = batch
    m.solve(p)
    np.testing.assert_array_equal(m.pop.get_solutions(), expected)
    assert calls == [15] * 6
    assert m.nfe_counter == 90


@pytest.mark.parametrize("bad", [np.nan, [], [1, np.inf]])
def test_invalid_constraints(bad):
    with pytest.raises(ValueError, match="constraint"):
        mm.Problem(mm.FloatVar(), objectives=lambda x: [0, 0], constraints=lambda x: bad).generate_agent()


def test_split_crowding_is_retained():
    pool = [mm.Agent(objectives=np.array([x, 1 - x])) for x in [0.0, 0.1, 0.2, 0.5, 1.0]]
    m = mm.NSGA2(1, 3)
    assert m.survivors(pool, [list(range(5))]) == [pool[0], pool[4], pool[3]]
    np.testing.assert_allclose(m._crowding, [np.inf, np.inf, 1.6])

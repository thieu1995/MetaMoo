import numpy as np

import metamoo as mm
from metamoo.utils.ref_point import normalized_intercepts


def test_intercepts_and_constant_objectives():
    costs = np.array([[1.0, 3.0], [3.0, 1.0], [2, 2]])
    np.testing.assert_allclose(normalized_intercepts(costs), [[0, 1], [1, 0], [0.5, 0.5]])
    np.testing.assert_allclose(normalized_intercepts([[1, 0], [1, 1]]), [[0, 0], [0, 1]])
    np.testing.assert_allclose(normalized_intercepts(np.ones((4, 4))), 0)


def test_feasible_ideal_and_reuse():
    p = mm.Problem(mm.FloatVar(0, 1), objectives=lambda x: (x[0], 1 - x[0]), constraints=lambda x: 0.5 - x[0])
    m = mm.NSGA3(4, 20, seed=0)
    m.solve(p)
    assert m.ideal[0] >= 0.5 and np.all(m.ideal <= m.pop.get_costs())
    m.update_ideal([mm.Agent(objectives=[-1, -1], violations=np.ones(1))])
    assert m.ideal[0] >= 0.5
    p.constraints = lambda x: 1
    m.solve(p)
    assert m.ideal is None


def test_empty_niches_prefer_closest():
    agents = [mm.Agent(objectives=[x, 1 - x]) for x in [0.0, 0.1, 0.9, 1.0]]
    selected = mm.Nsga3Selector(seed=7).do(agents, [range(4)], 2, np.eye(2))
    assert set(selected) == {agents[0], agents[3]}

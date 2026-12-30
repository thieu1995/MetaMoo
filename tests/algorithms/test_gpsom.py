import numpy as np

from metamoo import GPSOM, FloatVar, Problem


def test_bounded_gradient_and_counter():
    p = Problem(FloatVar([0, 0], [1, 1]), objectives=lambda x: (x[0] ** 2, x[1]))
    m = GPSOM(1, 3, swarm_size=2, steps=1, seed=1)
    m.solve(p)
    assert m.nfe_counter == 2 * (6 + 3 * 3)
    np.testing.assert_allclose(
        m.gradient(m.make_agent(np.array([1.0, 0.0])), np.array([0.5, 0.5])), [1, 0.5], atol=1e-6
    )


def test_constraint_gradient():
    p = Problem(FloatVar([0], [1]), objectives=lambda x: (0, 0), constraints=lambda x: (x[0] + 1, -4 * x[0]))
    m = GPSOM(1, 3, swarm_size=2, seed=2)
    m.solve(p)
    assert len(m.swarm.agents) == 6
    assert all(a.solution[0] == 0 for a in m.pop.agents)

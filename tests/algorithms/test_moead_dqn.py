import numpy as np

from metamoo import MOEADDQN
from metamoo.algorithms.moead_dqn import ReplayPolicy
from metamoo.core.benchmark import get_zdt1_problem
from metamoo.utils.network import DenseNetwork


def test_gradient_by_difference():
    net = DenseNetwork((2, 4, 2), np.random.default_rng(42))
    x = np.array([[0.7, 0.5], [0.2, -0.1]])
    hidden = net.forward(x)
    grads, dx = net.backward(hidden, np.ones_like(hidden[-1]))
    eps = 1.0e-6
    for w, g in zip(net.params + [x], grads + [dx]):
        for idx in np.ndindex(w.shape):
            old = w[idx]
            w[idx] = old + eps
            hi = net.predict(x).sum()
            w[idx] = old - eps
            lo = net.predict(x).sum()
            w[idx] = old
            np.testing.assert_allclose(g[idx], (hi - lo) / (2 * eps), atol=1.0e-7)


def test_delayed_target_and_forced_action():
    p = ReplayPolicy(2, np.random.default_rng(12), (8,), 0.01, 1, 4, 0.9, 2, 2)
    x = np.ones(2)
    assert p.choose(x) == 0
    p.remember(x, 0, 2.0, x)
    assert p.choose(x) == 1
    assert any(not np.array_equal(a, b) for a, b in zip(p.target, p.network.params))
    p.remember(x, 0, 0.0, x)
    assert p.memory[-1][2] == 2.0
    for a, b in zip(p.target, p.network.params):
        assert a is not b
        np.testing.assert_array_equal(a, b)


def test_default_network_steps():
    model = MOEADDQN(2, 10, seed=12)
    model.solve(get_zdt1_problem())
    assert model.uses.sum() == 20 and model.uses.min() > 0
    assert model.policy.network.steps == 5
    assert len(model.policy.memory) == 20

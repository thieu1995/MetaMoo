import numpy as np

from metamoo.algorithms.heemoea import regressors, swarm_features


def test_regression_views():
    rng = np.random.default_rng(4)
    x = rng.random((20, 5))
    y = np.column_stack((x[:, 0], 1 - x[:, 0]))
    assert swarm_features(x, y, rng)[0]
    out = regressors(x, y, rng)(x[:4])
    assert out.shape == (3, 4, 2)
    assert np.isfinite(out).all() and np.any(out.std(0) > 0)

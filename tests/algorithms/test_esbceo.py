import numpy as np

from metamoo.algorithms.esbceo import entropy, local_models


def test_entropy_non_ten_dimensions_and_fuzzy_interpolation():
    x = np.arange(30.0).reshape(10, 3)
    h = entropy(np.ones_like(x), x)
    np.testing.assert_allclose(h, 3 * np.log2(10))
    f = x[:, :2]
    p = local_models(x, f, 6, np.random.default_rng(2))
    np.testing.assert_allclose(p(x), f, atol=0.05)

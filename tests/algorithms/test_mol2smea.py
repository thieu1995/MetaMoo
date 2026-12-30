import numpy as np

from metamoo.algorithms.mol2smea import Line


def test_box_intersection_and_projection():
    x = np.array([[0.0, 0.4], [0.4, 0.4], [1.0, 0.4]])
    line = Line(x[1], x[0], x, x[:, 0])
    np.testing.assert_allclose(line.expand(line.position(np.array([0.0, 1.0]))), x[[2, 0]], atol=1e-12)
    assert np.isfinite(Line(x[1], x[1], x, x[:, 0]).direction).all()

"""Small Gaussian-kernel support vector classifier."""

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import cdist, pdist


def margin(x, positive):
    """Return a decision function using the box-constrained soft-margin dual."""
    y = np.where(positive, 1.0, -1.0)
    dist = pdist(x, "sqeuclidean")
    scale = np.median(dist[dist > 0]) if np.any(dist > 0) else 1.0

    def kernel(points):
        return 1 + np.exp(-cdist(points, x, "sqeuclidean") / scale)

    q = kernel(x) * np.outer(y, y)

    def dual(a):
        prod = np.dot(q, a)
        return 0.5 * (a @ prod) - a.sum(), prod - 1

    result = minimize(dual, np.zeros(len(y)), jac=True, method="L-BFGS-B", bounds=[(0.0, 10.0)] * len(y))
    weights = result.x * y
    return lambda points: np.dot(kernel(points), weights)

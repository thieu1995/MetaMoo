"""Adaptive geometry estimation for many-objective optimization."""

import numpy as np
from scipy.spatial.distance import cdist

from metamoo.algorithms.age2 import GeometryOptimizer


class AGEMOEA(GeometryOptimizer):
    @staticmethod
    def estimate(x, extremes):
        n, m = x.shape
        if n <= m:
            return 1.0
        projection = x.mean(axis=1)
        distance = np.linalg.norm(x - projection[:, None], axis=1)
        distance[extremes] = np.inf
        center = projection[distance.argmin()]
        if not 0 < center < 1:
            return 1.0
        p = -np.log(m) / np.log(center)
        return min(p, 20.0) if p > 0.1 else 1.0

    @staticmethod
    def distances(x, p):
        return cdist(x, x, metric="minkowski", p=p)

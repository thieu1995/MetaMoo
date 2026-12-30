"""Distribution control of weight vectors in MOEA/D."""

import numpy as np

from metamoo.algorithms.moead import MOEAD, aggregate
from metamoo.utils.ref_point import simplex_design
from metamoo.utils.selection import normalize


def transform(weights, p):
    m = weights.shape[1]
    return np.where(weights <= 1 / m, weights * p * m, 1 - (1 - weights) * (1 - p) * m / (m - 1))


def landmark(costs):
    x = normalize(costs)
    means = x.mean(axis=1)
    d = np.linalg.norm(x - means[:, None], axis=1)
    return means[d.argmin()]


class MOEADDCWV(MOEAD):
    """Control the location of the equal-coordinate reference point."""

    batch_variation = True

    def __init__(self, epoch, pop_size, *, p=None, n_neighbors=None, **kwargs):
        if n_neighbors is None:
            n_neighbors = max(2, (pop_size + 9) // 10)
        super().__init__(epoch, pop_size, n_neighbors=n_neighbors, aggregation="inverse", **kwargs)
        self.p = None if p == -1 else p
        if self.p is not None and not 0 <= self.p <= 1:
            raise ValueError("p must be in [0,1] or None for dynamic control")

    def initial_weights(self):
        self.base = simplex_design(self.problem.n_objs, self.pop_size, self.ref_dirs)
        self.intermediate = 1 / self.problem.n_objs if self.p is None else self.p
        return transform(self.base, self.intermediate)

    def scalarize(self, values, indices):
        span = self.costs.max(axis=0) - self.ideal
        normalized = (values - self.ideal) / np.where(span > 0, span, 1)
        return aggregate(normalized, self.weights[indices], 0.0, "inverse")

    def pre_evolve_hook(self, epoch):
        if self.p is None:
            self.intermediate = landmark(self.costs)
            self.set_weights(transform(self.base, self.intermediate))

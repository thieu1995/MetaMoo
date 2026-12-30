"""Dynamic constrained NSGA-III (Jiao et al.)."""

import numpy as np

from metamoo.algorithms.nsga3 import NSGA3
from metamoo.core.prototype import Population
from metamoo.utils.pareto import front_indices


def reduce_boundary(initial, progress, cp):
    if progress >= 1:
        return np.zeros_like(initial)
    z = 1e-8
    return np.maximum(0, initial * np.exp(-np.log1p(initial / z) * progress**cp) - z)


class DCNSGA3(NSGA3):
    """Relax the constraints independently and rank an augmented objective space."""

    def __init__(self, epoch, pop_size, *, cp=5.0, **kwargs):
        super().__init__(epoch, pop_size, **kwargs)
        if not 0 < cp < np.inf:
            raise ValueError("cp must be positive and finite")
        self.cp = cp

    def post_initialization_hook(self):
        super().post_initialization_hook()
        initial = self.pop.get_constraints().max(axis=0)
        self.initial_boundary = np.where(initial > 0, initial, 1)
        self.boundary = self.initial_boundary.copy()

    def mating(self):
        violation = np.maximum(self.pop.get_constraints() - self.boundary, 0).sum(axis=1)
        a, b = self.pairs(2 * self.pop_size)
        return np.where(violation[a] <= violation[b], a, b).reshape(2, self.pop_size)

    def environmental_selection(self, pool):
        residual = np.maximum(pool.get_constraints(), 0)
        valid = np.flatnonzero((residual <= self.boundary).all(axis=1))
        cv = (residual / self.initial_boundary).sum(axis=1) / max(1, residual.shape[1])
        if len(valid) <= self.pop_size:
            return [pool.agents[i] for i in np.argsort(cv, kind="stable")[: self.pop_size]]
        x = pool.get_costs()[valid]
        self.ideal = x.min(axis=0)
        fronts = front_indices(np.column_stack((x, cv[valid])), self.pop_size)
        return self.selector.do(
            [pool.agents[i] for i in valid], fronts, self.pop_size, self.ref_points, self.ideal
        )

    def evolve(self, epoch):
        self.boundary = reduce_boundary(self.initial_boundary, epoch / self.epoch, self.cp)
        pool = Population(self.pop.agents + self.children(*self.mating()))
        self.pop = Population(self.environmental_selection(pool))

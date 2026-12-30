"""Multiple fitness evaluation stages for constrained optimization."""

import numpy as np

from metamoo.algorithms._cooperation import CooperativeOptimizer
from metamoo.algorithms.spea2 import SPEA2
from metamoo.core.prototype import Population
from metamoo.utils.constraints import mean_violation
from metamoo.utils.distance import shifted_distances
from metamoo.utils.selection import normalize, unit


class AngularStrength(SPEA2):
    @staticmethod
    def distances(values):
        rays = unit(values)
        d = np.maximum(0, 1 - np.dot(rays, rays.T))
        zero = np.all(rays == 0, axis=1)
        d[np.ix_(zero, zero)] = 0
        np.fill_diagonal(d, np.inf)
        return d


def transformed_fitness(values, cv):
    d = shifted_distances(normalize(values))
    np.fill_diagonal(d, np.inf)
    k = int(np.sqrt(len(d))) - 1
    density = 1 / (2 + np.partition(d, k, axis=1)[:, k])
    return AngularStrength.fitness(np.column_stack((density, cv)))[0]


class CMOEA_MS(CooperativeOptimizer):
    """Switch strength assignment according to the current feasible fraction."""

    def __init__(self, epoch, pop_size, *, threshold=0.5, **kwargs):
        super().__init__(epoch, pop_size, **kwargs)
        if not 0 <= threshold <= 1:
            raise ValueError("threshold must be in [0,1]")
        self.threshold = threshold

    def post_initialization_hook(self):
        self.stage = "joint"
        self.scores = transformed_fitness(self.pop.get_costs(), mean_violation(self.pop.get_constraints()))

    def evolve(self, epoch):
        children = self.breed(self.pop, self.scores, self.pop_size)
        pool = Population(self.pop.agents + children)
        cv = mean_violation(pool.get_constraints())
        values = pool.get_costs()
        if (epoch + 1) >= 0.1 * (self.epoch + 1) and np.mean(cv <= 0) > self.threshold:
            self.stage = "priority"
            scores, d = AngularStrength.fitness(values, cv)
        else:
            self.stage = "joint"
            scores = transformed_fitness(values, cv)
            d = AngularStrength.distances(values)
        keep = SPEA2.survivors(scores, d, self.pop_size)
        self.pop = Population([pool.agents[i] for i in keep])
        self.scores = scores[keep]

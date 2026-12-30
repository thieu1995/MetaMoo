"""Nondominated neighbor-based immune algorithm."""

import numpy as np

from metamoo.algorithms.nsga1 import GeneticOptimizer
from metamoo.core.prototype import Population
from metamoo.utils.distance import calculate_crowding_distance


def clone_counts(values, target):
    weights = calculate_crowding_distance(values)
    finite = np.isfinite(weights)
    if not finite.any() or weights[finite].max() == 0:
        weights.fill(1.0)
    else:
        weights[~finite] = 2 * weights[finite].max()
    quotas = target * weights / weights.sum()
    return np.ceil(np.nextafter(quotas, -np.inf)).astype(int)


class NNIA(GeneticOptimizer):
    def __init__(self, *args, active=20, clones=100, **kwargs):
        super().__init__(*args, **kwargs)
        if any(not isinstance(k, int) or k < 1 for k in (active, clones)):
            raise ValueError("active and clones must be positive integers")
        self.active, self.clones = active, clones

    def select(self, pool):
        front = self.find_extreme_points(pool)
        self.pop = Population(self.sort_pop_by_crowding_distance(front)[: self.pop_size])

    def post_initialization_hook(self):
        self.select(self.pop.agents)

    def evolve(self, epoch):
        counts = clone_counts(self.pop.agents[: self.active], self.clones)
        clones = np.repeat(np.arange(len(counts)), counts)
        mates = self.generator.integers(len(counts), size=len(clones))
        self.select(self.pop.agents + self.children(clones, mates))

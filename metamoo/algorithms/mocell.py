"""Synchronous multiobjective cellular genetic algorithm."""

from math import isqrt

import numpy as np

from metamoo.algorithms._ranked import scores_from_fronts
from metamoo.algorithms.nsga1 import GeneticOptimizer
from metamoo.core.prototype import Population
from metamoo.utils.distance import calculate_crowding_distance
from metamoo.utils.pareto import rank_agents


def neighborhoods(n):
    rows = max(i for i in range(1, isqrt(n) + 1) if n % i == 0)
    grid = np.arange(n).reshape(rows, -1)
    around = np.stack(
        [np.roll(grid, (i, j), axis=(0, 1)).ravel() for i in (-1, 0, 1) for j in (-1, 0, 1)], axis=1
    )
    return np.unique(around, axis=1)


class MOCell(GeneticOptimizer):
    def __init__(self, *args, feedback=20, **kwargs):
        super().__init__(*args, **kwargs)
        if not isinstance(feedback, int) or feedback < 0:
            raise ValueError("feedback must be a nonnegative integer")
        self.feedback = feedback

    def post_initialization_hook(self):
        self.neighbors = neighborhoods(self.pop_size)
        self.update_archive(self.pop.agents)

    def mating(self):
        rank, score = scores_from_fronts(self.pop.get_costs(), rank_agents(self.pop.agents))
        n, k = self.neighbors.shape
        a, b = self.neighbors[np.arange(n), self.generator.integers(k, size=(2, 2, n))]
        choose = (rank[a] < rank[b]) | ((rank[a] == rank[b]) & (score[a] >= score[b]))
        return np.where(choose, a, b)

    def evolve(self, epoch):
        children = self.children(*self.mating())
        current = self.pop.agents
        survivors = current.copy()
        for i, (old, new) in enumerate(zip(current, children)):
            if self.dominates(old, new):
                continue
            if self.dominates(new, old):
                survivors[i] = new
            else:
                neighbors = [current[j] for j in self.neighbors[i] if j != i]
                d = calculate_crowding_distance([old, *neighbors, new])
                if d[-1] > d[0]:
                    survivors[i] = new
        self.update_archive(children)
        k = min(self.feedback, len(self.archive), self.pop_size)
        positions = self.generator.choice(self.pop_size, k, replace=False)
        for i, j in zip(positions, self.generator.choice(len(self.archive), k, replace=False)):
            survivors[i] = self.archive[j]
        self.pop = Population(survivors)

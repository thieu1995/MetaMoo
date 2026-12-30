"""Fast approximation-guided evolutionary multiobjective algorithm."""

import numpy as np

from metamoo.algorithms._cooperation import tournaments
from metamoo.algorithms.nsga1 import GeneticOptimizer
from metamoo.core.prototype import Population
from metamoo.utils.distance import calculate_crowding_distance
from metamoo.utils.pareto import front_indices, rank_agents


def reduce_approximation(values, targets, n):
    error = np.max(values[:, None, :] - targets[None, :, :], axis=2)
    keep = np.arange(len(values))
    while len(keep) > n:
        current = error[keep]
        # Each removal changes only those columns for which it is the best match.
        best = current.argmin(axis=0)
        first, second = np.partition(current, 1, axis=0)[:2]
        loss = np.tile(first, (len(keep), 1))
        loss[best, np.arange(len(targets))] = second
        loss.sort(axis=1)
        keep = np.delete(keep, np.lexsort(loss.T)[0])
    return keep


class AGEII(GeneticOptimizer):
    def __init__(self, *args, epsilon=0.1, **kwargs):
        super().__init__(*args, **kwargs)
        if not 0 <= epsilon < np.inf:
            raise ValueError("epsilon must be finite and nonnegative")
        self.epsilon = epsilon

    def grid(self, values):
        if self.epsilon:
            values = np.floor(values / self.epsilon) * self.epsilon
        return np.unique(values, axis=0)

    def post_initialization_hook(self):
        grid = self.grid(self.pop.get_costs())
        self.targets = grid[front_indices(grid, limit=1)[0]]

    def mating(self):
        f = self.pop.get_costs()
        eligible = []
        scores = np.empty(len(f))
        for rank, front in enumerate(rank_agents(self.pop.agents), 1):
            scores[front] = calculate_crowding_distance(f[front])
            eligible.extend(np.asarray(front)[self.generator.random(len(front)) < 1 / rank])
        winners = tournaments(self.generator, -scores[eligible], 2 * len(f))
        return np.array(eligible)[winners].reshape(2, -1)

    def evolve(self, epoch):
        children = self.children(*self.mating())
        f = Population(children).get_costs()
        grid = np.unique(np.vstack((self.targets, self.grid(f))), axis=0)
        self.targets = grid[front_indices(grid, limit=1)[0]]
        upper = self.targets + self.epsilon
        pool = self.pop.agents + [
            a
            for a in children
            if not np.any(np.all(upper <= a.costs, axis=1) & np.any(upper < a.costs, axis=1))
        ]
        keep = reduce_approximation(Population(pool).get_costs(), self.targets, self.pop_size)
        self.pop = Population([pool[i] for i in keep])

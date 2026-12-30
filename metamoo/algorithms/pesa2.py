"""Region-based selection in PESA-II."""

import numpy as np

from metamoo.algorithms.nsga1 import GeneticOptimizer
from metamoo.core.prototype import Population
from metamoo.utils.grid import cells, thin
from metamoo.utils.pareto import rank_agents


class PESA2(GeneticOptimizer):
    def __init__(self, *args, divisions=10, **kwargs):
        super().__init__(*args, **kwargs)
        if not isinstance(divisions, int) or divisions < 1:
            raise ValueError("divisions must be a positive integer")
        self.divisions = divisions

    def mating(self):
        groups = cells(self.pop.get_costs(), self.divisions)
        counts = np.array([len(g) for g in groups])
        a, b = self.generator.integers(len(groups), size=(2, 2 * self.pop_size))
        winners = np.where(counts[a] <= counts[b], a, b)
        return np.array([self.generator.choice(groups[i]) for i in winners]).reshape(2, -1)

    def evolve(self, epoch):
        pool = self.pop.agents + self.children(*self.mating())
        front = [pool[i] for i in rank_agents(pool, limit=1)[0]]
        if len(front) > self.pop_size:
            groups = cells(Population(front).get_costs(), self.divisions)
            front = [front[i] for i in thin(groups, self.pop_size, self.generator)]
        self.pop = Population(front)

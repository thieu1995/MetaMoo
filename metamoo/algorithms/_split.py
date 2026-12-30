"""GA survival with complete fronts followed by a method-specific split."""

import numpy as np

from metamoo.algorithms.nsga1 import GeneticOptimizer
from metamoo.core.prototype import Population
from metamoo.utils.pareto import rank_agents


class SplitFrontGA(GeneticOptimizer):
    def post_initialization_hook(self):
        self.ideal = self.pop.get_costs().min(0)

    def mating(self):
        return self.pairs(self.pop_size)

    def split(self, f, accepted, size):
        """Return indices from f[accepted:] in the original coordinate system."""
        raise NotImplementedError

    def evolve(self, epoch):
        pool = self.pop.agents + self.children(*self.mating())
        fronts = rank_agents(pool, self.pop_size)
        indices = [i for group in fronts for i in group]
        f = Population(pool).get_costs()
        self.ideal = np.minimum(self.ideal, f.min(0))
        k = len(indices) - len(fronts[-1])
        if len(indices) > self.pop_size:
            last = self.split(f[indices], k, self.pop_size - k)
            indices = indices[:k] + [indices[i] for i in last]
        self.pop = Population([pool[i] for i in indices])

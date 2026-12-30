"""Constrained coevolution with an unconstrained helper (Tian et al.)."""

import numpy as np

from metamoo.algorithms._cooperation import CooperativeOptimizer, strength_selection
from metamoo.algorithms.spea2 import SPEA2
from metamoo.core.prototype import Population


class CCMO(CooperativeOptimizer):
    """Two independent mating pools exchange evaluated children only."""

    @property
    def initial_size(self):
        return self.pop_size * 2

    def post_initialization_hook(self):
        self.helper = Population(self.pop.agents[self.pop_size :])
        self.pop = Population(self.pop.agents[: self.pop_size])
        self.primary_scores = SPEA2.fitness(self.pop.get_costs(), self.pop.get_cv())[0]
        self.helper_scores = SPEA2.fitness(self.helper.get_costs())[0]

    def evolve(self, epoch):
        n = self.pop_size
        a, b = ((n + 1) // 2, n // 2) if self.variation == "ga" else (n, n)
        children = self.breed(self.pop, self.primary_scores, a) + self.breed(
            self.helper, self.helper_scores, b
        )
        pool = self.pop.agents + children
        self.pop, self.primary_scores = strength_selection(pool, n, np.array([p.cv for p in pool]))
        self.helper, self.helper_scores = strength_selection(self.helper.agents + children, n)

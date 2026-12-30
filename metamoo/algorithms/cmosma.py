"""Train separate decision maps for constrained and unconstrained populations."""

import numpy as np

from metamoo.algorithms._cooperation import strength_selection
from metamoo.algorithms.ccmo import CCMO
from metamoo.core.prototype import Population
from metamoo.utils.som import DecisionMap


class CMOSMA(CCMO):
    """Constrained and unconstrained cooperative selection with independent maps."""

    def __init__(self, epoch, pop_size, *, neighbors=5, rate=0.7, **kwargs):
        super().__init__(epoch, pop_size, **kwargs)
        self.neighbors, self.rate = neighbors, rate

    def post_initialization_hook(self):
        super().post_initialization_hook()
        self.maps = [
            DecisionMap(p.get_solutions(), self.problem.n_objs - 1, self.neighbors, self.rate)
            for p in (self.pop, self.helper)
        ]

    def evolve(self, epoch):
        n, rng = self.pop_size, self.generator
        new = []
        for pop, som in zip((self.pop, self.helper), self.maps):
            x = pop.get_solutions()
            order = som.assign(x, rng, epoch, self.epoch)
            mates = [rng.choice(order[row]) if rng.random() < 0.9 else rng.integers(n) for row in som.near]
            a, b = x[order], x[mates]
            children = self.crossover.batch(np.vstack((a, b)), np.vstack((b, a)))
            new += self.make_agents(self.mutator.batch(children))
        pool = self.pop.agents + new
        self.pop, self.primary_scores = strength_selection(pool, n, Population(pool).get_cv())
        self.helper, self.helper_scores = strength_selection(self.helper.agents + new, n)
        self.maps[0].observe(self.pop.get_solutions())
        self.maps[1].observe(self.helper.get_solutions())

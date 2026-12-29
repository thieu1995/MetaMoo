"""Real-valued differential evolution with Pareto survival."""

import numpy as np

from metamoo.core.optimizer import Optimizer
from metamoo.core.prototype import Population
from metamoo.core.selector import Nsga2Selector


class NSDE(Optimizer):
    """DE/rand/1/bin with non-dominated sorting and front-local crowding."""

    min_population = 4
    selector_type = Nsga2Selector

    def __init__(self, epoch, pop_size, scale=0.5, cr=0.7, seed=None, repairer=None, **kwargs):
        super().__init__(seed, repairer, **kwargs)
        if not 0 < scale <= 2 or not 0 <= cr <= 1:
            raise ValueError("Expected scale in (0, 2] and cr in [0, 1]")
        self.scale, self.cr = scale, cr
        self.epoch, self.pop_size = epoch, pop_size
        self.selector = self.selector_type()

    def trial(self, values, target):
        # Map three distinct offsets around the excluded target index.
        indices = self.generator.choice(len(values) - 1, 3, replace=False)
        a, b, c = values[indices + (indices >= target)]
        mask = self.generator.random(values.shape[1]) < self.cr
        mask[self.generator.integers(len(mask))] = True
        return np.where(mask, a + self.scale * (b - c), values[target])

    def compete(self, parent, child):
        return [parent, child]

    def survivors(self, pool, fronts):
        return self.selector.do(pool, fronts, self.pop_size)

    def evolve(self, epoch):
        values = self.pop.get_solutions()
        pool = []
        for i, parent in enumerate(self.pop.agents):
            child = self.make_agent(self.trial(values, i))
            pool.extend(self.compete(parent, child))
        fronts, _ = self.non_dominated_sorting(pool)
        self.pop = Population(self.survivors(pool, fronts))

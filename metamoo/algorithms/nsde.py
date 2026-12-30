"""Real-valued differential evolution with Pareto survival."""

import numpy as np

from metamoo.core.optimizer import Optimizer
from metamoo.core.prototype import Population
from metamoo.core.selector import Nsga2Selector
from metamoo.utils.pareto import rank_agents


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

    def donor_indices(self, n):
        """Sample ordered triples without replacement in linear memory."""
        target = np.arange(n)
        a = self.generator.integers(n - 1, size=n)
        b = self.generator.integers(n - 2, size=n)
        b += b >= a
        c = self.generator.integers(n - 3, size=n)
        c += c >= np.minimum(a, b)
        c += c >= np.maximum(a, b)
        indices = np.stack([a, b, c])
        return indices + (indices >= target)

    def trials(self, values):
        if type(self).trial is not NSDE.trial:
            return np.array([self.trial(values, i) for i in range(len(values))])
        n, d = values.shape
        a, b, c = values[self.donor_indices(n)]
        mask = self.generator.random(values.shape) < self.cr
        mask[np.arange(n), self.generator.integers(d, size=n)] = True
        return np.where(mask, a + self.scale * (b - c), values)

    def competition(self, children):
        return [a for pair in zip(self.pop.agents, children) for a in self.compete(*pair)]

    def reduce(self, pool):
        return self.survivors(pool, rank_agents(pool, limit=self.pop_size))

    def evolve(self, epoch):
        children = self.make_agents(self.trials(self.pop.get_solutions()))
        pool = self.competition(children)
        self.pop = Population(self.reduce(pool))

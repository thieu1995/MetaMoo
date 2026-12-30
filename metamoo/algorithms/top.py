"""Start from a constrained scalar search and then diversify by Pareto rank."""

import numpy as np

from metamoo.algorithms.nsga2 import NSGA2
from metamoo.core.prototype import Population
from metamoo.utils.pareto import rank_agents
from metamoo.utils.selection import normalize


class ToP(NSGA2):
    """Two-phase constrained search by differential evolution."""

    def __init__(self, epoch, pop_size, *, cutoff=0.9, **kwargs):
        super().__init__(epoch, pop_size, **kwargs)
        if not 0 <= cutoff <= 1:
            raise ValueError("cutoff must be in [0,1]")
        self.cutoff = cutoff

    def post_initialization_hook(self):
        super().post_initialization_hook()
        self.spread = 1.0
        self.transition = None

    def evolve(self, epoch):
        n, rng = self.pop_size, self.generator
        x, cv = self.pop.get_solutions(), self.pop.get_cv()
        a, b, c = rng.integers(n, size=(3, n))
        if self.transition is None and (
            epoch / self.epoch > self.cutoff or ((cv == 0).mean() > 1 / 3 and self.spread < 0.2)
        ):
            self.transition = epoch
        if self.transition is None:
            mean = self.pop.get_costs().mean(1)
            base = np.where(rng.random(n) < 0.5, np.arange(n), mean.argmin())
            y = 0.5 * (x[base] + x[a] + x[b] - x[c])
            new = Population(self.make_agents(self.mutator.batch(y)))
            win = (new.get_cv() < cv) | ((new.get_cv() == cv) & (new.get_costs().mean(1) < mean))
            for i in np.flatnonzero(win):
                self.pop.agents[i] = new.agents[i]
            feasible = self.pop.get_costs()[self.pop.get_cv() == 0]
            if len(feasible) >= 3:
                values = np.sort(normalize(feasible).sum(1))
                self.spread = values[len(values) // 3 - 1] - values[0]
        else:
            y = x[self.mating()[0]] + 0.5 * (x[b] - x[c])
            pool = self.pop.agents + self.make_agents(self.mutator.batch(y))
            self.pop = Population(self.survivors(pool, rank_agents(pool, n)))

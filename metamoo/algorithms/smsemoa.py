"""Steady-state hypervolume selection."""

import numpy as np

from metamoo.algorithms.nsga1 import GeneticOptimizer
from metamoo.utils.pareto import rank_agents
from metamoo.utils.volume import exclusive_contributions, reference_margin


class SMSEMOA(GeneticOptimizer):
    """SMS-EMOA with last-front hypervolume deletion."""

    def __init__(self, epoch, pop_size, *, protect_extremes=True, samples=10000, **kwargs):
        super().__init__(epoch, pop_size, **kwargs)
        if not isinstance(samples, int) or samples < 1:
            raise ValueError("samples must be positive")
        self.samples, self.protect_extremes = samples, protect_extremes

    def victim(self, x):
        if len(x) == 1:
            return 0
        ids = np.unique(x, axis=0, return_index=True)[1]
        if len(ids) < len(x):
            return np.setdiff1d(np.arange(len(x)), ids)[0]
        if x.shape[1] == 2 and len(x) > 2 and self.protect_extremes:
            order = np.argsort(x[:, 0])
            widths = np.diff(x[order, 0])
            heights = -np.diff(x[order, 1])
            return order[1:-1][np.argmin(widths[1:] * heights[:-1])]
        hv = exclusive_contributions(x, reference_margin(x), self.generator, self.samples)
        return hv.argmin()

    def evolve(self, epoch):
        agents = self.pop.agents
        for _ in range(self.pop_size):
            parents = self.generator.choice(self.pop_size, 2, replace=False)
            agents.append(self.offspring([agents[j] for j in parents]))
            last = rank_agents(agents)[-1]
            worst = self.victim(np.array([agents[j].costs for j in last]))
            agents.pop(last[worst])

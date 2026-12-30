"""Nondominated sorting local search (Chen et al.)."""

import numpy as np
from scipy.spatial.distance import cdist

from metamoo.core.optimizer import Optimizer
from metamoo.core.prototype import Population
from metamoo.utils.pareto import rank_agents


def farthest(x, n, rng):
    keep = np.unique(np.r_[x.argmin(0), x.argmax(0)]).tolist()
    if len(keep) > n:
        return rng.choice(keep, n, replace=False)
    d = cdist(x, x)
    while len(keep) < n:
        gap = d[:, keep].min(1)
        gap[keep] = -1
        keep.append(gap.argmax())
    return keep


class NSLS(Optimizer):
    """Sequential two-sided local search with a maximin split front."""

    def __init__(self, epoch, pop_size, *, mu=0.5, delta=0.1, **kwargs):
        super().__init__(**kwargs)
        if not np.isfinite(mu) or not 0 <= delta < np.inf:
            raise ValueError("Use finite mu and nonnegative delta")
        self.epoch, self.pop_size, self.mu, self.delta = epoch, pop_size, mu, delta

    def evolve(self, epoch):
        local = self.pop.agents.copy()
        for i in range(self.pop_size):
            for j in range(self.problem.n_dims):
                a, b = self.generator.choice(self.pop_size, 2, replace=False)
                offset = self.generator.normal(self.mu, self.delta) * (
                    local[a].solution[j] - local[b].solution[j]
                )
                x = np.tile(local[i].solution, (2, 1))
                x[:, j] += [offset, -offset]
                trials = self.make_agents(x)
                scores = [int(self.dominates(t, local[i])) - int(self.dominates(local[i], t)) for t in trials]
                if max(scores) >= 0:
                    local[i] = trials[self.generator.choice(np.flatnonzero(np.array(scores) == max(scores)))]
        pool = self.pop.agents + local
        fronts = rank_agents(pool, self.pop_size)
        keep = [i for row in fronts[:-1] for i in row]
        last = np.array(fronts[-1])
        f = np.array([pool[i].costs for i in last])
        keep.extend(last[farthest(f, self.pop_size - len(keep), self.generator)])
        self.pop = Population([pool[i] for i in keep])

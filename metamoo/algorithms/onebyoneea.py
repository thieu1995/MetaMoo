"""One-by-one selection for many-objective search."""

import numpy as np

from metamoo.algorithms.nsga1 import GeneticOptimizer
from metamoo.core.prototype import Population
from metamoo.utils.selection import unit


def sequential_selection(x, n, zeta):
    m = x.shape[1]
    length = np.linalg.norm(x, axis=1)
    rays = unit(x)
    distance = 1 - np.dot(rays, rays.T)
    remaining = np.arange(len(x))
    chosen, ranks = [], []
    rank = 0
    while len(chosen) < n:
        rank += 1
        near, dominated = [], []
        step = 0
        while len(remaining):
            score = length
            if rank == 1 and step < m:
                score = np.linalg.norm(np.delete(x, step, axis=1), axis=1)
            idx = remaining[score[remaining].argmin()]
            chosen.append(idx)
            ranks.append(rank)
            step += 1
            remaining = remaining[remaining != idx]
            close = distance[idx, remaining] < zeta
            near.extend(remaining[close])
            remaining = remaining[~close]
            worse = (x[remaining] >= x[idx]).all(axis=1)
            dominated.extend(remaining[worse])
            remaining = remaining[~worse]
        if rank == 1:
            first = len(chosen)
            adjust = len(dominated) <= n
        remaining = np.asarray(near + dominated, int)
    if adjust:
        zeta *= np.exp((first / n - 1) / m)
    return chosen[:n], np.asarray(ranks[:n]), zeta


class OneByOneEA(GeneticOptimizer):
    """Adaptive angular suppression followed by rank-based tournaments."""

    def __init__(self, epoch, pop_size, *, zeta=1.0, **kwargs):
        super().__init__(epoch, pop_size, **kwargs)
        if not 0 < zeta <= 2:
            raise ValueError("Initial cosine distance must be in (0,2]")
        self.initial_zeta = zeta

    def post_initialization_hook(self):
        self.zeta = self.initial_zeta
        self.ideal = self.pop.get_costs().min(axis=0)
        self.ranks = np.ones(self.pop_size)

    def evolve(self, epoch):
        u = unit(self.pop.get_costs())
        d = 1 - np.dot(u, u.T)
        np.fill_diagonal(d, np.inf)
        spread = np.sort(d, axis=1)[:, : max(1, (self.pop_size + 9) // 10 - 1)].sum(axis=1)
        a, b = self.pairs(2 * self.pop_size)
        win = (self.ranks[a] < self.ranks[b]) | ((self.ranks[a] == self.ranks[b]) & (spread[a] >= spread[b]))
        pool = self.pop.agents + self.children(*np.where(win, a, b).reshape(2, -1))
        costs = np.array([p.costs for p in pool])
        self.ideal = np.minimum(self.ideal, costs.min(axis=0))
        keep, self.ranks, self.zeta = sequential_selection(costs - self.ideal, self.pop_size, self.zeta)
        self.pop = Population([pool[j] for j in keep])

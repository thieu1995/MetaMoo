"""Objective reduction and diversity improvement (He and Yen)."""

import numpy as np
from scipy.spatial.distance import cdist

from metamoo.algorithms.nsga1 import GeneticOptimizer
from metamoo.core.prototype import Population
from metamoo.utils.pareto import front_indices
from metamoo.utils.selection import normalize


def achievement(f, ideal):
    weights = np.maximum(np.eye(f.shape[1]), 1e-6)
    return np.column_stack([np.max((f - ideal) / w, axis=1) for w in weights])


def groups(f):
    """Assign overflow points to their next preferred unfilled group."""
    n, m = f.shape
    if n < m:
        raise ValueError("pop_size must be at least the number of objectives")
    capacity = n // m + (np.arange(m) < n % m)
    costs = achievement(f, f.min(0))
    result = [[] for _ in range(m)]
    pending = np.arange(n)
    while len(pending):
        choice = np.where(capacity > 0, costs[pending], np.inf).argmin(1)
        rest = []
        for j in range(m):
            rows = pending[choice == j]
            ordered = rows[costs[rows, j].argsort(kind="stable")]
            result[j].extend(ordered[: capacity[j]])
            rest.extend(ordered[capacity[j] :])
            capacity[j] = max(0, capacity[j] - len(rows))
        pending = np.asarray(rest, int)
    return [np.array(g) for g in result]


def diversify(f, targets, n):
    inside = (f <= targets.max(0)).all(1)
    ids = np.flatnonzero(inside)
    if len(ids) <= n:
        i, j = np.triu_indices(len(targets), 1)
        guide = np.vstack((targets, (targets[i] + targets[j]) / 2))
        outside = np.flatnonzero(~inside)
        order = cdist(f[outside], guide).min(1).argsort()
        return np.r_[ids, outside[order[: n - len(ids)]]]
    front = ids[front_indices(f[ids], 1)[0]]
    if len(front) <= n:
        rest = np.setdiff1d(ids, front)
        order = cdist(f[rest], f[front]).min(1).argsort()[::-1]
        return np.r_[front, rest[order[: n - len(front)]]]
    scaled = normalize(np.vstack((f, targets)))[front]
    d = cdist(scaled, scaled)
    np.fill_diagonal(d, np.inf)
    keep = np.ones(len(front), bool)
    while keep.sum() > n:
        drop = d.min(axis=1).argmin()
        d[drop, :] = d[:, drop] = np.inf
        keep[drop] = False
    return front[keep]


class MaOEARD(GeneticOptimizer):
    """Balanced target search followed by objective-space diversification."""

    def post_initialization_hook(self):
        self.targets = None

    def update_targets(self, pool):
        self.targets = Population([pool.agents[g[0]] for g in groups(pool.get_costs())])

    def evolve(self, epoch):
        if epoch <= self.epoch // 2:
            f = self.pop.get_costs()
            survivors = []
            for j, g in enumerate(groups(f)):
                i, k = self.generator.choice(g, (2, len(g)))
                pool = [self.pop.agents[h] for h in g] + self.children(i, k)
                scores = achievement(Population(pool).get_costs(), f.min(0))[:, j]
                survivors.extend(pool[h] for h in scores.argsort()[: len(g)])
            self.pop = Population(survivors)
            return
        if self.targets is None:
            self.update_targets(self.pop)
            x = self.targets.get_solutions()
            extra = x[np.arange(self.pop_size - len(x)) % len(x)]
            new = self.make_agents(extra * self.generator.normal(1, 0.2, extra.shape)) if len(extra) else []
            self.pop = Population(self.targets.agents + new)
        pool = Population(self.pop.agents + self.children(*self.pairs(self.pop_size)))
        keep = diversify(pool.get_costs(), self.targets.get_costs(), self.pop_size)
        self.pop = Population([pool.agents[i] for i in keep])
        self.update_targets(Population(self.pop.agents + self.targets.agents))

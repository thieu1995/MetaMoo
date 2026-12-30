"""Hyperplane-assisted evolutionary search (Chen et al.)."""

import numpy as np

from metamoo.algorithms.nsga1 import GeneticOptimizer
from metamoo.core.prototype import Population
from metamoo.utils.pareto import rank_agents
from metamoo.utils.ref_point import simplex_design
from metamoo.utils.selection import angles, normalize


def promising(x):
    order = x.argsort(axis=0, kind="stable")
    rank = order.argsort(axis=0)
    result = np.zeros(len(x), bool)
    for i in np.flatnonzero(rank.min(1) > 0):
        neighbors = x[order[rank[i] - 1, np.arange(x.shape[1])]]
        design = np.column_stack((neighbors[:, :-1], np.ones(len(neighbors))))
        coeff, _, r, _ = np.linalg.lstsq(design, neighbors[:, -1], rcond=None)
        if r == len(neighbors):
            result[i] = x[i, -1] <= np.r_[x[i, :-1], 1] @ coeff
    return result


class HpaEA(GeneticOptimizer):
    """Prefer potentially superior solutions and fill gaps by angle."""

    def post_initialization_hook(self):
        self.dirs = simplex_design(self.problem.n_objs, self.pop_size)
        self.upper = np.full(self.problem.n_objs, np.inf)
        self.promising = np.array([], int)

    def evolve(self, epoch):
        n = self.pop_size
        parents = self.generator.permutation(
            np.r_[self.promising, self.generator.integers(n, size=n - len(self.promising))]
        )
        pool = self.pop.agents + self.children(parents, np.roll(parents, 1))
        inside = [a for a in pool if np.all(a.costs <= self.upper)]
        if len(inside) >= n:
            pool = inside
        self.upper = Population(pool).get_costs().max(0)
        fronts = rank_agents(pool, n)
        ids = np.concatenate(fronts)
        x = normalize(np.array([pool[i].costs for i in ids]))
        priority = np.zeros(len(ids), int)
        elite = np.arange(len(ids)) < len(ids) - len(fronts[-1])
        if len(ids) == n:
            elite = np.arange(n) < len(fronts[0])
        elif len(fronts) == 1:
            elite = promising(x)
            d = angles(x, self.dirs)
            labels = d.argmin(1)
            for j in np.unique(labels):
                priority[np.where(labels == j, d[:, j], np.inf).argmin()] = 2
            if epoch + 1 > 0.8 * (self.epoch + 1):
                bins = max(1, 2 * n // (3 * x.shape[1]))
                for col in x.T:
                    labels = np.minimum((col * bins).astype(int), bins - 1)
                    for j in np.unique(labels):
                        group = np.flatnonzero(labels == j)
                        if j == 0 or not (priority[group].any() or elite[group].any()):
                            priority[group[0]] = 1
        priority[elite] = 3
        distance = angles(x, x)
        keep = []
        nearest = np.full(len(x), np.pi)
        for _ in range(n):
            i = np.argmax(nearest + 4 * priority)
            keep.append(i)
            priority[i] = -1
            nearest = np.minimum(nearest, distance[i])
        self.pop = Population([pool[ids[i]] for i in keep])
        self.promising = np.flatnonzero(elite[keep])

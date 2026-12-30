"""Directed sampling for large-scale multiobjective optimization (Qin et al.)."""

import numpy as np

from metamoo.algorithms.nsga2 import NSGA2
from metamoo.core.prototype import Population
from metamoo.utils.clustering import kmeans
from metamoo.utils.pareto import rank_agents
from metamoo.utils.ref_point import simplex_design
from metamoo.utils.selection import angles, normalize, unit


class LMOEADS(NSGA2):
    """Alternate guided and within-population reproduction."""

    def __init__(self, epoch, pop_size, *, centers=10, samples=30, **kwargs):
        super().__init__(epoch, pop_size, **kwargs)
        if not all(isinstance(k, int) and k >= 1 for k in (centers, samples)):
            raise ValueError("centers and samples must be positive")
        self.centers, self.samples = centers, samples

    def post_initialization_hook(self):
        self.w = simplex_design(self.problem.n_objs, self.pop_size)

    def guides(self):
        _, centers = kmeans(self.w, self.centers, self.generator)
        w = np.vstack((np.eye(self.problem.n_objs), centers))
        f = normalize(self.pop.get_costs())
        a = angles(f, w)
        labels = a.argmin(1)
        best = []
        for i, ray in enumerate(unit(w)):
            row = np.flatnonzero(labels == i)
            if len(row):
                best.append(row[(f[row] @ ray).argmin()])
            else:
                free = np.setdiff1d(np.arange(len(f)), best)
                best.append(free[a[free, i].argmin()] if len(free) else a[:, i].argmin())
        x = self.pop.get_solutions()[best]
        extent = np.linalg.norm(self.problem.ub - self.problem.lb)
        points = []
        for origin in (self.problem.lb, self.problem.ub):
            r = self.generator.uniform(0, extent, (self.samples, len(x), 1))
            points.append((origin + r * unit(x - origin)).reshape(-1, x.shape[1]))
        return self.find_extreme_points(self.make_agents(np.vstack(points)))

    def reproduce(self, guides):
        x = self.pop.get_solutions()
        other = Population(guides).get_solutions() if guides else x
        b = self.generator.integers(len(other), size=len(x))
        y = self.mutator.batch(self.crossover.batch(x, other[b]))
        pool = self.pop.agents + guides + self.make_agents(np.unique(y, axis=0))
        f = normalize(Population(pool).get_costs())
        a = angles(f, self.w)
        labels = a.argmin(1)
        if len(np.unique(labels)) * 3 < self.pop_size * 2:
            n = min(len(pool), self.pop_size)
            self.pop = Population(self.selector.do(pool, rank_agents(pool, n), n))
        else:
            norm = np.linalg.norm(f, axis=1)
            score = np.where(norm > 0, np.cos(a.min(1)) / np.maximum(norm, 1e-15), np.inf)
            keep = [np.where(labels == i, score, -np.inf).argmax() for i in np.unique(labels)]
            self.pop = Population([pool[i] for i in keep])

    def evolve(self, epoch):
        self.reproduce(self.guides())
        self.reproduce([])

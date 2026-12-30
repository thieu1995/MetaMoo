"""Decomposition by rotating epsilon constraints (Chen et al.)."""

import numpy as np
from scipy.spatial.distance import cdist

from metamoo.algorithms.nsga1 import GeneticOptimizer
from metamoo.core.prototype import Population


def limits(n, d):
    levels = max(2, int(np.ceil(n ** (1 / d) - 1e-12)))
    indices = [i * (levels**d - 1) // (n - 1) for i in range(n)]
    return np.array([[(i // levels**j) % levels for j in range(d)] for i in indices]) / (levels - 1)


def assign(diff):
    violation = np.maximum(diff, 0).sum(1)
    if violation.min() > 0:
        return violation.argmin()
    return np.where(violation == 0, -diff.sum(1), np.inf).argmin()


class DMOEAeC(GeneticOptimizer):
    """Maintain a neighborhood of upper bounds per scalar subproblem."""

    def __init__(self, epoch, pop_size, *, interval=0.2, **kwargs):
        super().__init__(epoch, pop_size, **kwargs)
        if not 0 < interval <= 1:
            raise ValueError("interval must lie in (0,1]")
        self.period = max(1, int(np.ceil(interval * epoch)))

    def refresh(self, trials):
        front = self.find_extreme_points((self.archive or []) + trials)
        x = Population(front).get_costs()
        keep = np.unique(np.r_[x.argmin(0), x.argmax(0)]).tolist()
        if len(keep) > self.pop_size:
            keep = self.generator.choice(keep, self.pop_size, replace=False).tolist()
        d = cdist(x, x)
        while len(keep) < min(self.pop_size, len(x)):
            distance = d[:, keep].min(1)
            distance[keep] = -1
            keep.append(distance.argmax())
        self.archive = [front[i] for i in keep]
        self.nadir = x[keep].max(0)

    def post_initialization_hook(self):
        self.bounds_grid = limits(self.pop_size, self.problem.n_objs - 1)
        grid = self.bounds_grid
        self.local = cdist(grid, grid).argsort(1)[:, : max(2, int(np.ceil(self.pop_size / 10)))]
        self.ideal = self.pop.get_costs().min(0)
        self.utility = np.ones(self.pop_size)
        self.refresh(self.pop.agents)

    def reduced(self, f):
        span = self.nadir - self.ideal
        return np.delete((f - self.ideal) / np.where(span > 0, span, 1), self.main, axis=-1)

    def scalar(self, f):
        return f[..., self.main] + 1e-6 * np.delete(f, self.main, axis=-1).sum(-1)

    def rotate(self):
        self.main = self.generator.integers(self.problem.n_objs)
        f = self.reduced(self.pop.get_costs())
        d = cdist(self.bounds_grid, f, "cityblock")
        order = np.empty(self.pop_size, int)
        for j in self.generator.permutation(self.pop_size):
            order[j] = d[j].argmin()
            d[:, order[j]] = np.inf
        self.pop = Population([self.pop.agents[i] for i in order])
        self.previous = self.scalar(self.pop.get_costs())

    def offer(self, a):
        self.ideal = np.minimum(self.ideal, a.costs)
        diff = self.reduced(a.costs) - self.bounds_grid
        j = assign(diff)
        count = int(np.ceil(self.pop_size / 100))
        for i in self.generator.permutation(self.local[j]):
            other = self.pop.agents[i].costs
            old = np.maximum(self.reduced(other) - self.bounds_grid[i], 0).sum()
            new = np.maximum(diff[i], 0).sum()
            if new < old or (old == new == 0 and self.scalar(a.costs) < self.scalar(other)):
                self.pop.agents[i] = a.copy()
                count -= 1
                if not count:
                    break

    def evolve(self, epoch):
        if (epoch - 1) % self.period == 0:
            self.rotate()
        if epoch % 10 == 0:
            score = self.scalar(self.pop.get_costs())
            gain = (self.previous - score) / np.maximum(np.abs(self.previous), 1e-12)
            self.utility = np.where(gain > 0.001, 1, np.maximum(0, 0.95 + 50 * gain) * self.utility)
            self.previous = score
        boundary = np.flatnonzero((self.bounds_grid == 1).sum(1) == 1)
        boundary = boundary[self.bounds_grid[boundary].sum(1) == 1]
        for batch in np.array_split(np.arange(self.pop_size), min(5, self.pop_size)):
            tasks = self.generator.permutation(boundary)[: len(batch)].tolist()
            while len(tasks) < len(batch):
                ids = self.generator.integers(self.pop_size, size=10)
                tasks.append(ids[self.utility[ids].argmax()])
            trials = []
            for task in tasks:
                pool = self.local[task] if self.generator.random() < 0.9 else self.pop_size
                parents = self.generator.choice(pool, 2, replace=False)
                child = self.offspring([self.pop.agents[i] for i in parents])
                self.offer(child)
                trials.append(child)
            self.refresh(trials)

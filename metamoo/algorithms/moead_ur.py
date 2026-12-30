"""MOEA/D updating weights when required."""

import numpy as np

from metamoo.algorithms.moead import aggregate
from metamoo.algorithms.moead_awa import sparse_front
from metamoo.algorithms.moead_uraw import MOEADURAW
from metamoo.utils.clustering import kmeans
from metamoo.utils.pareto import front_indices
from metamoo.utils.selection import unit


def spread_schedule(costs):
    values = np.unique(costs, axis=0)
    first = values[front_indices(values, 1)[0]]
    index = np.linalg.norm(unit(first.T), ord=2) / 4
    threshold = np.polyval([-1.989e-5, 0.0002034, 0.03376, 0.2373], costs.shape[1])
    interval, rate = (12, 0.25) if index <= threshold else (28, 0.075)
    tolerance = np.polyval([-0.4707, 0.8644, -0.1508, 0.05745], index)
    return interval, rate, max(0, tolerance)


class MOEADUR(MOEADURAW):
    """Progress-triggered redistribution with local generations."""

    def __init__(
        self,
        epoch,
        pop_size,
        *,
        start=0.2,
        finish=0.93,
        groups=10,
        interval=None,
        tolerance=None,
        variation="ga",
        **kwargs,
    ):
        super().__init__(epoch, pop_size, variation=variation, **kwargs)
        if not 0 <= start <= finish <= 1 or not isinstance(groups, int) or groups < 1:
            raise ValueError("Invalid adaptation window or group count")
        if interval is not None and (not isinstance(interval, int) or interval < 1):
            raise ValueError("Invalid interval")
        if tolerance is not None and not 0 <= tolerance < np.inf:
            raise ValueError("Invalid improvement tolerance")
        self.start, self.finish, self.groups = start, finish, groups
        self.interval, self.tolerance = interval, tolerance

    def post_initialization_hook(self):
        super().post_initialization_hook()
        self.original = self.weights.copy()
        self.external = sparse_front(self.pop.agents, self.pop_size)
        self.k = self.problem.n_objs
        self.baseline = None
        self.local_evaluations = 0

    def split_search(self):
        labels, _ = kmeans(self.costs, self.groups, self.generator)
        pool = self.pop.agents + self.external
        new = []
        for j in np.unique(labels):
            idx = np.flatnonzero(labels == j)
            if len(np.unique(self.costs[idx], axis=0)) < 3:
                continue
            box = self.original[idx]
            local = box.min(axis=0) + self.original * np.ptp(box, axis=0)
            fitness = aggregate(np.array([a.costs for a in pool])[:, None, :], local, self.ideal)
            parents = np.unique(fitness.argmin(axis=0))
            for pair in self.generator.choice(parents, (len(idx), 2)):
                child = self.offspring([pool[i] for i in pair])
                self.ideal = np.minimum(self.ideal, child.costs)
                new.append(child)
                pool.append(child)
        self.local_evaluations += len(new)
        if new:
            self.update_archive(new)
        fitness = aggregate(np.array([a.costs for a in pool])[:, None, :], self.weights, self.ideal)
        for j in np.unique(fitness.argmin(axis=0)):
            best = np.flatnonzero(fitness[j] == fitness[j].min())
            self.offer(pool[j], best)

    def evolve(self, epoch):
        children = self.sweep()
        if epoch > self.finish * self.epoch:
            return
        self.external = sparse_front(self.external + children, len(self.external) + len(children))
        if epoch < self.start * self.epoch:
            return
        ids = np.arange(self.pop_size)
        if self.baseline is None:
            period, rate, rho = spread_schedule(self.costs)
            self.period = self.interval or period
            self.rho = rho if self.tolerance is None else self.tolerance
            self.rate = max(1, int(rate * self.pop_size + 0.5)) / self.pop_size
            self.baseline = self.scalarize(self.costs, ids)
            return
        if epoch % self.period == 0:
            now = self.scalarize(self.costs, ids)
            change = (self.baseline - now) / np.maximum(self.baseline, 1e-12)
            if abs(change.mean()) <= self.rho:
                self.redistribute(offset=0.001)
                self.split_search()
                self.external = []
            self.baseline = self.scalarize(self.costs, ids)

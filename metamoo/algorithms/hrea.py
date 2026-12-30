"""Hierarchy ranking for multimodal search (Li et al.)."""

import numpy as np
from scipy.spatial.distance import cdist

from metamoo.algorithms._cooperation import CooperativeOptimizer
from metamoo.algorithms.commea import harmonic, prune, spacing
from metamoo.core.prototype import Population
from metamoo.utils.pareto import dominance_matrix, front_indices


def radius(x):
    span = np.ptp(x, axis=0)
    return 0.2 * np.exp(np.log(span).mean()) if (span > 0).all() else 0.0


def layers(x, f, epsilon):
    first = np.array(front_indices(f, 1)[0])
    keep = first
    rest = np.setdiff1d(np.arange(len(f)), keep)
    r = radius(x)
    while len(rest):
        rest = rest[cdist(x[rest], x[keep]).min(1) >= r]
        if not len(rest):
            break
        group = rest[front_indices(f[rest], 1)[0]]
        scaled = f[group] * (1 - epsilon)
        good = ~dominance_matrix(np.vstack((f[first], scaled)))[:, len(first) :].any(0)
        keep = np.r_[keep, group[good]]
        if not good.all():
            break
        rest = np.setdiff1d(rest, group)
    return keep


class HREA(CooperativeOptimizer):
    """Use local dominance in the population and hierarchical archive selection."""

    def __init__(self, epoch, pop_size, *, epsilon=0.3, **kwargs):
        super().__init__(epoch, pop_size, **kwargs)
        if not 0 <= epsilon <= 1:
            raise ValueError("epsilon must lie in [0,1]")
        self.epsilon = epsilon

    def refresh(self, pool, progress):
        x, f = pool.get_solutions(), pool.get_costs()
        eps = self.epsilon
        if progress < 0.5:
            eps = 2 * (1 - eps) / (1 + 2 * progress) + 2 * eps - 1
        ids = layers(x, f, eps)
        bonus = np.ones(len(f))
        if len(ids) > self.pop_size:
            fronts = front_indices(f[ids])
            quota = int(np.ceil(self.pop_size / len(fronts)))
            small, large = [], []
            for group in fronts:
                if len(group) < quota:
                    small.extend(ids[group])
                    bonus[ids[group]] += quota - len(group)
                else:
                    large.extend(ids[group])
            large = np.array(large, int)
            selected = prune(x[large], f[large], self.pop_size - len(small), False)
            ids = np.asarray(small + large[selected].tolist(), int)
        self.hierarchy = Population([pool.agents[i] for i in ids])
        self.priority = -harmonic(x[ids]) * bonus[ids] if len(ids) > 1 else np.zeros(1)

    def post_initialization_hook(self):
        self.refresh(self.pop, 0)

    def evolve(self, epoch):
        if (epoch - 1) / self.epoch >= 0.5 and self.generator.random() < 0.5:
            children = self.breed(self.hierarchy, self.priority, self.pop_size)
        else:
            children = self.breed(self.pop, -harmonic(self.pop.get_solutions()), self.pop_size)
        pool = Population(self.pop.agents + children)
        x = pool.get_solutions()
        near = cdist(x, x) <= radius(x)
        local = (near & dominance_matrix(pool.get_costs())).sum(0) / near.sum(0)
        keep = np.lexsort((-spacing(x), local))[: self.pop_size]
        self.pop = Population([pool.agents[i] for i in keep])
        self.refresh(Population(self.hierarchy.agents + children), epoch / self.epoch)
        if epoch == self.epoch:
            self.pop = self.hierarchy

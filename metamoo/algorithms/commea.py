"""Coevolution of local and global Pareto sets (Li et al.)."""

import numpy as np
from scipy.spatial.distance import cdist

from metamoo.algorithms._cooperation import CooperativeOptimizer
from metamoo.core.prototype import Population
from metamoo.utils.pareto import dominance_matrix, front_indices
from metamoo.utils.selection import normalize


def strength(f, x=None):
    d = dominance_matrix(f)
    if x is not None:
        dist = cdist(x, x)
        d &= dist < dist.mean() / (4 if x.shape[1] <= 8 else 2)
    return d.T @ d.sum(1)


def harmonic(x):
    x = normalize(x)
    d = cdist(x, x)
    np.fill_diagonal(d, np.inf)
    return (len(x) - 1) / (1 / np.maximum(d, 1e-15)).sum(1)


def spacing(x, k=2):
    d = cdist(x, x)
    return np.sort(d, axis=1)[:, 1 : k + 1].sum(1)


def prune(x, f, n, local):
    ids = np.arange(len(x))
    while len(ids) > n:
        dx = spacing(x[ids])
        if local:
            df = spacing(f[ids])
            dx = dx / max(dx.max(), 1e-15) + df / max(df.max(), 1e-15)
        ids = np.delete(ids, dx.argmin())
    return ids


class CoMMEA(CooperativeOptimizer):
    """Explore the global Pareto set and nearby local decision niches."""

    def __init__(self, epoch, pop_size, *, epsilon=0.2, **kwargs):
        super().__init__(epoch, pop_size, **kwargs)
        if not 0 <= epsilon < np.inf:
            raise ValueError("epsilon must be finite and nonnegative")
        self.epsilon = epsilon

    @property
    def initial_size(self):
        return self.pop_size * 2

    def post_initialization_hook(self):
        self.global_pop = Population(self.pop.agents[: self.pop_size])
        self.pop = Population(self.pop.agents[self.pop_size :])
        self.global_score = strength(self.global_pop.get_costs())
        self.local_score = strength(self.pop.get_costs(), self.pop.get_solutions())

    def select(self, pool, local, progress):
        x, f = pool.get_solutions(), pool.get_costs()
        n = self.pop_size
        ids = np.arange(len(f))
        if local:
            eps = max(-np.log2(1.5 * progress), self.epsilon)
            fronts = front_indices(f)
            relaxed = (1 + eps) * f[fronts[0]]
            dominated = np.zeros(len(f), bool)
            for row in relaxed:
                dominated |= (row <= f).all(1) & (row < f).any(1)
            dominated[fronts[0]] = False
            ids = ids[~dominated]
            if len(ids) < n:
                spread = harmonic(x)
                order = [i for front in fronts for i in sorted(front, key=lambda i: -spread[i])]
                return Population([pool.agents[i] for i in order[:n]])
        score = strength(f[ids], x[ids] if local else None)
        if (score == 0).sum() < n:
            spread = spacing(x[ids]) if local else harmonic(x[ids])
            ids = ids[np.lexsort((-spread, score))[:n]]
        else:
            ids = ids[score == 0]
            ids = ids[prune(x[ids], f[ids], n, local)]
        return Population([pool.agents[i] for i in ids])

    def evolve(self, epoch):
        n = self.pop_size
        progress = epoch / self.epoch
        trials = self.breed(self.global_pop, self.global_score, max(1, (n + 2) // 4)) + self.breed(
            self.pop, self.local_score, n
        )
        self.global_pop = self.select(Population(self.global_pop.agents + trials), False, progress)
        self.pop = self.select(Population(self.pop.agents + trials), True, progress)
        self.global_score = -harmonic(self.global_pop.get_solutions())
        if progress < 0.5:
            self.global_score += strength(self.global_pop.get_costs())
        dx = spacing(self.pop.get_solutions(), n // 2)
        self.local_score = 1 / (1 + dx / max(dx.mean(), 1e-15))

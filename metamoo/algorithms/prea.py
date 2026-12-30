"""Promising region selection (Yuan et al.)."""

import numpy as np
from scipy.spatial.distance import cdist

from metamoo.algorithms.nsga1 import GeneticOptimizer
from metamoo.core.prototype import Population


def indicator(x):
    ratio = np.maximum.reduce([col / col[:, None] for col in x.T]) - 1
    result = np.where(ratio <= 0, -ratio.T, ratio)
    np.fill_diagonal(result, np.inf)
    return result


def region(x, d, size):
    values = d.min(1)
    ids = np.flatnonzero(values >= 0)
    if len(ids) <= size:
        return np.argsort(-values, kind="stable")[:size]
    inner = ids.copy()
    while len(inner) > size:
        score = d[np.ix_(inner, inner)].min(1)
        inner = np.delete(inner, score.argmin())
    upper = x[inner].max(0)
    ids = ids[(x[ids] <= upper).all(1)]
    y = x / upper
    projected = y - y.mean(1, keepdims=True)
    spacing = cdist(projected, projected)
    np.fill_diagonal(spacing, np.inf)
    while len(ids) > size:
        distances = spacing[np.ix_(ids, ids)]
        i, j = np.unravel_index(distances.argmin(), distances.shape)
        score = d[np.ix_(ids, ids)].min(1)
        ids = np.delete(ids, i if score[i] < score[j] else j)
    return ids


class PREA(GeneticOptimizer):
    """Relative-indicator mating and two-pass region selection."""

    def __init__(self, epoch, pop_size, *, local=0.7, **kwargs):
        super().__init__(epoch, pop_size, **kwargs)
        if not 0 <= local <= 1:
            raise ValueError("local must lie in [0,1]")
        self.local = local

    def post_initialization_hook(self):
        f = self.pop.get_costs()
        self.ideal = f.min(0)
        self.indicators = indicator(f - self.ideal + 1e-6)

    def evolve(self, epoch):
        n = self.pop_size
        mate = np.where(
            self.generator.random(n) < self.local,
            self.indicators.argmin(1),
            self.generator.integers(n, size=n),
        )
        pool = Population(self.pop.agents + self.children(np.arange(n), mate))
        f = pool.get_costs()
        self.ideal = np.minimum(self.ideal, f.min(0))
        x = f - self.ideal + 1e-6
        d = indicator(x)
        ids = region(x, d, n)
        self.pop = Population([pool.agents[i] for i in ids])
        self.indicators = d[np.ix_(ids, ids)]

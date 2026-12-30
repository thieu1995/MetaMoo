"""Simple indicator-based evolutionary search."""

import numpy as np

from metamoo.algorithms.nsga1 import GeneticOptimizer
from metamoo.core.prototype import Population
from metamoo.utils.pareto import dominance_matrix
from metamoo.utils.volume import exclusive_contributions


class SIBEA(GeneticOptimizer):
    """Rank by dominator count and recompute losses after each deletion."""

    def __init__(self, epoch, pop_size, *, indicator=None, margin=0.1, samples=10000, **kwargs):
        super().__init__(epoch, pop_size, **kwargs)
        if not 0 < margin < np.inf or not isinstance(samples, int) or samples < 1:
            raise ValueError("Invalid margin or number of samples")
        self.indicator, self.margin, self.samples = indicator, margin, samples

    def loss(self, x, ref):
        if self.indicator is None:
            return exclusive_contributions(x, ref, self.generator, self.samples)
        total = self.indicator(x)
        return np.array([total - self.indicator(np.delete(x, i, axis=0)) for i in range(len(x))])

    def select(self, x):
        counts = dominance_matrix(x).sum(axis=0)
        cutoff = np.partition(counts, self.pop_size - 1)[self.pop_size - 1]
        keep = np.flatnonzero(counts < cutoff)
        last = np.flatnonzero(counts == cutoff)
        ref = x[last].max(axis=0) + self.margin
        while len(last) + len(keep) > self.pop_size:
            loss = self.loss(x[last], ref)
            j = self.generator.choice(np.flatnonzero(loss == loss.min()))
            last = np.delete(last, j)
        return np.r_[keep, last]

    def evolve(self, epoch):
        pairs = self.generator.integers(self.pop_size, size=(2, self.pop_size))
        pool = self.pop.agents + self.children(*pairs)
        keep = self.select(np.array([a.costs for a in pool]))
        self.pop = Population([pool[i] for i in keep])

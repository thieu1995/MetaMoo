"""Stochastic ranking by two quality indicators."""

import numpy as np
from scipy.special import logsumexp

from metamoo.algorithms.nsga1 import GeneticOptimizer
from metamoo.core.prototype import Population
from metamoo.utils.distance import shifted_distances


def indicators(x):
    eps = x[:, 0, None] - x[:, 0]
    for c in x.T[1:]:
        np.maximum(eps, c[:, None] - c, out=eps)
    np.fill_diagonal(eps, np.inf)
    convergence = -logsumexp(-eps / 0.05, axis=0)
    distance = shifted_distances(x)
    distance[np.triu_indices(len(x))] = np.inf
    return np.vstack((convergence, distance.min(axis=1)))


def stochastic_rank(scores, pc, rng):
    n = scores.shape[1]
    order = list(range(n))
    for _ in range((n + 1) // 2):
        changed = False
        choices = (rng.random(n - 1) >= pc).astype(int)
        for j, c in enumerate(choices):
            a, b = order[j : j + 2]
            if scores[c, a] < scores[c, b]:
                order[j], order[j + 1] = b, a
                changed = True
        if not changed:
            break
    return order


class SRA(GeneticOptimizer):
    """Multiple-indicator ranking without deterministic aggregation."""

    def __init__(self, epoch, pop_size, *, pc=None, **kwargs):
        super().__init__(epoch, pop_size, **kwargs)
        if pc is not None and not 0 <= pc <= 1:
            raise ValueError("pc must be a probability")
        self.pc = pc

    def evolve(self, epoch):
        mates = self.generator.integers(self.pop_size, size=(2, self.pop_size))
        pool = self.pop.agents + self.children(*mates)
        pc = self.generator.uniform(0.4, 0.6) if self.pc is None else self.pc
        scores = indicators(np.array([a.costs for a in pool]))
        order = stochastic_rank(scores, pc, self.generator)
        self.pop = Population([pool[i] for i in order[: self.pop_size]])

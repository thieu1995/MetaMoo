"""Indicator-based evolutionary algorithm (Zitzler and Künzli, 2004)."""

import numpy as np
from scipy.special import logsumexp

from metamoo.algorithms.nsga1 import GeneticOptimizer
from metamoo.core.prototype import Population
from metamoo.utils.selection import normalize


def additive_epsilon(values):
    """I(i, j) is the largest component of cost(i) - cost(j)."""
    x = normalize(values)
    result = x[:, 0, None] - x[:, 0]
    for col in x.T[1:]:
        np.maximum(result, col[:, None] - col, out=result)
    return result


def log_contributions(indicator, kappa):
    scale = np.abs(indicator).max()
    result = -(indicator / (scale or 1)) / kappa
    np.fill_diagonal(result, -np.inf)
    return result


def indicator_survivors(contributions, size):
    """Remove the largest loss and exclude its row from every remaining sum."""
    active = np.arange(len(contributions))
    while len(active) > size:
        loss = logsumexp(contributions[np.ix_(active, active)], axis=0)
        active = np.delete(active, loss.argmax())
    return active


class IBEA(GeneticOptimizer):
    """Adaptive epsilon-IBEA with log-domain loss minimization."""

    def __init__(self, *args, kappa=0.05, **kwargs):
        super().__init__(*args, **kwargs)
        if not np.isfinite(kappa) or kappa < np.finfo(float).tiny:
            raise ValueError("kappa must be finite and positive")
        self.kappa = kappa

    def contributions(self, values):
        return log_contributions(additive_epsilon(values), self.kappa)

    def mating(self):
        score = logsumexp(self.contributions(self.pop.get_costs()), axis=0)
        a, b = self.pairs(2 * self.pop_size)
        return np.where(score[a] <= score[b], a, b).reshape(2, self.pop_size)

    def select(self, pool):
        matrix = self.contributions(Population(pool).get_costs())
        keep = indicator_survivors(matrix, self.pop_size)
        return [pool[i] for i in keep]

    def evolve(self, epoch):
        children = self.children(*self.mating())
        self.pop = Population(self.select(self.pop.agents + children))

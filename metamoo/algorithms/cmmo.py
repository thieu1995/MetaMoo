"""Multimodal search in the decision and objective spaces (Ming et al.)."""

import numpy as np
from scipy.spatial.distance import cdist

from metamoo.algorithms._cooperation import CooperativeOptimizer
from metamoo.algorithms.spea2 import SPEA2
from metamoo.core.prototype import Population


def margin_dominance(f, epsilon):
    diff = f[None, :, :] - f[:, None, :]
    return (diff >= epsilon).all(2) & (diff > epsilon).any(2)


def density(x):
    d = cdist(x, x)
    np.fill_diagonal(d, np.inf)
    k = int(np.sqrt(len(x))) - 1
    return d, 1 / (2 + np.partition(d, k, axis=1)[:, k])


def select(pop, n, epsilon=None):
    f = pop.get_costs()
    distance, dx = density(pop.get_solutions())
    d = margin_dominance(f, 0 if epsilon is None else epsilon)
    score = d.T @ d.sum(1) + dx
    df = np.zeros(len(f))
    if epsilon is None:
        other, df = density(f)
        distance += other
        score += df
    keep = np.asarray(SPEA2.survivors(score, distance, n))
    order = np.lexsort((score[keep], df[keep], dx[keep])).argsort()
    return Population([pop.agents[i] for i in keep]), order


class CMMO(CooperativeOptimizer):
    """Two cooperating populations preserve multiple decisions per trade-off."""

    @property
    def initial_size(self):
        return 2 * self.pop_size

    def post_initialization_hook(self):
        n = self.pop_size
        aux = Population(self.pop.agents[n:])
        self.maximum = max(0, aux.get_costs().max(0).sum())
        self.epsilon = self.maximum
        self.helper, self.secondary = select(aux, n, self.epsilon)
        self.pop, self.primary = select(Population(self.pop.agents[:n]), n)

    def evolve(self, epoch):
        n = self.pop_size
        progress = epoch / self.epoch
        if progress < 0.2:
            self.epsilon = 0
        elif progress < 0.8:
            self.epsilon *= 0.9
            if self.epsilon <= 0.1:
                self.epsilon = progress * self.maximum
        trials = self.breed(self.pop, self.primary, (n + 1) // 2) + self.breed(
            self.helper, self.secondary, n // 2
        )
        self.pop, self.primary = select(Population(self.pop.agents + trials), n)
        self.helper, self.secondary = select(Population(self.helper.agents + trials), n, self.epsilon)
        self.maximum = max(0, min(self.maximum, self.helper.get_costs().sum(1).max()))

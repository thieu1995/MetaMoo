"""Rank proximity, crowding and violation before constrained strength selection."""

import numpy as np
from scipy.spatial.distance import cdist

from metamoo.algorithms._cooperation import CooperativeOptimizer, strength_selection
from metamoo.algorithms.spea2 import SPEA2
from metamoo.core.prototype import Population
from metamoo.utils.pareto import front_indices
from metamoo.utils.selection import normalize


def violation(g):
    if not g.shape[1]:
        return np.zeros(len(g))
    g = np.maximum(g, 0)
    high = g.max(0)
    return (g / np.where(high > 0, high, 1)).mean(1)


def levels(f):
    ranks = np.empty(len(f))
    for i, row in enumerate(front_indices(f)):
        ranks[row] = i
    return ranks


def transform(pop, epsilon):
    x = normalize(pop.get_costs())
    proximity = x.sum(1)
    d = cdist(x, x)
    np.fill_diagonal(d, np.inf)
    radius = len(x) ** (-1 / x.shape[1])
    weight = np.where(proximity[:, None] <= proximity, 0.5, 1.5)
    density = np.linalg.norm(weight * np.maximum(0, 1 - d / radius), axis=1)
    rank = levels(np.column_stack((proximity, density)))
    cv = violation(pop.get_constraints())
    return np.column_stack((rank + epsilon * cv, cv))


class TSTI(CooperativeOptimizer):
    """Screen by transformed ranks, then enforce constraint dominance."""

    def __init__(self, epoch, pop_size, *, epsilon=0.05, growth=1.01, **kwargs):
        super().__init__(epoch, pop_size, **kwargs)
        if epsilon < 0 or growth < 1:
            raise ValueError("Expected epsilon >= 0 and growth >= 1")
        self.initial_epsilon, self.growth = epsilon, growth

    def post_initialization_hook(self):
        self.epsilon = self.initial_epsilon
        self.criteria = transform(self.pop, self.epsilon)
        cv = self.criteria[:, 1]
        self.fit = levels(self.criteria) + cv / (1 + cv)

    def evolve(self, epoch):
        n = self.pop_size
        if epoch <= 0.4 * (self.epoch + 1):
            new = Population(self.breed(self.pop, self.fit, n))
            pool = Population(self.pop.agents + new.agents)
            cv = violation(pool.get_constraints())
            score = levels(np.vstack((self.criteria, transform(new, self.epsilon)))) + cv / (1 + cv)
            keep = score.argsort(kind="stable")[:n]
            self.pop, self.fit = Population([pool.agents[i] for i in keep]), score[keep]
            self.epsilon *= self.growth
            self.criteria = transform(self.pop, self.epsilon)
        else:
            fit = SPEA2.fitness(self.pop.get_costs(), self.pop.get_cv())[0]
            pool = self.pop.agents + self.breed(self.pop, fit, n)
            self.pop, self.fit = strength_selection(pool, n, Population(pool).get_cv())

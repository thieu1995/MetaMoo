"""Rank and secondary-score tournaments shared by NSGA variants."""

import numpy as np

from metamoo.algorithms.nsga1 import GeneticOptimizer
from metamoo.core.prototype import Population
from metamoo.utils.distance import calculate_crowding_distance


def scores_from_fronts(f, fronts):
    ranks = np.empty(len(f), int)
    scores = np.empty(len(f))
    for i, group in enumerate(fronts):
        ranks[group] = i
        scores[group] = calculate_crowding_distance(f[group])
    return ranks, scores


def signs(problem):
    if problem.directions is None:
        return np.ones(problem.n_objs)
    return np.array([1.0 if d == "min" else -1.0 for d in problem.directions])


class RankedGA(GeneticOptimizer):
    """Carry split-front scores into mating. Larger secondary scores are better."""

    def ranking(self, f, epoch):
        raise NotImplementedError

    def select(self, pool, epoch):
        values = Population(pool)
        cv = values.get_cv()
        f = values.get_costs()
        ranks = np.zeros(len(f), int)
        scores = np.zeros(len(f))
        feasible = cv == 0
        if feasible.any():
            ranks[feasible], scores[feasible] = self.ranking(f[feasible], epoch)
        keep = np.lexsort((-scores, ranks, cv))[: self.pop_size]
        self.pop = Population([pool[j] for j in keep])
        self.ranks = ranks[keep]
        self.scores = scores[keep]
        self.cv = cv[keep]

    def post_initialization_hook(self):
        self.select(self.pop.agents, 0)

    def mating(self):
        a, b = self.pairs(2 * self.pop_size)
        better = (self.ranks[a] < self.ranks[b]) | (
            (self.ranks[a] == self.ranks[b]) & (self.scores[a] >= self.scores[b])
        )
        win = (self.cv[a] < self.cv[b]) | ((self.cv[a] == self.cv[b]) & better)
        return np.where(win, a, b).reshape(2, -1)

    def evolve(self, epoch):
        self.select(self.pop.agents + self.children(*self.mating()), epoch)

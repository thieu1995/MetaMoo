"""Pareto front estimation and dimensional similarity (Li et al.)."""

import numpy as np

from metamoo.algorithms.maoeacss import angular_matrix, crowded_pair
from metamoo.algorithms.maoeard import achievement
from metamoo.algorithms.nsga1 import GeneticOptimizer
from metamoo.core.prototype import Population
from metamoo.utils.ref_point import normalized_intercepts


def margin(x):
    d = np.zeros((len(x), len(x)))
    for col in x.T:
        d += np.abs(col[:, None] - col) / (1 + np.minimum(col[:, None], col))
    return d


def fitness(f):
    extreme = np.unique(achievement(f, f.min(0)).argmin(0))
    x = normalized_intercepts(f)
    key = x[x.max(1).argmin()]
    q = np.linalg.norm(key) * np.sqrt(f.shape[1])
    score = x.sum(1) if q <= 1 else x.max(1)
    k = int(np.sqrt(len(f)))
    d = np.partition(margin(x), k, axis=1)[:, k]
    return score + 1 / (2 + d), extreme


class PeEA(GeneticOptimizer):
    """Use directional extremes and local dimensional margin for selection."""

    def mating(self):
        f = self.pop.get_costs()
        s, _ = fitness(f)
        a, b = self.pairs(2 * len(f))
        better = (f[a] < f[b]).any(1)
        worse = (f[b] < f[a]).any(1)
        return np.where(np.where(better == worse, s[a] <= s[b], better), a, b).reshape(2, -1)

    def evolve(self, epoch):
        pool = Population(self.pop.agents + self.children(*self.mating()))
        f = pool.get_costs()
        score, extreme = fitness(f)
        d = angular_matrix(f)
        keep = np.setdiff1d(np.arange(len(f)), extreme)
        if len(extreme) >= self.pop_size:
            ids = extreme[score[extreme].argsort()[: self.pop_size]]
        else:
            while len(keep) + len(extreme) > self.pop_size:
                i, j = crowded_pair(d[np.ix_(keep, keep)])
                keep = np.delete(keep, i if score[keep[i]] > score[keep[j]] else j)
            ids = np.r_[keep, extreme]
        self.pop = Population([pool.agents[i] for i in ids])

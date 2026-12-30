"""Enhanced constrained many-objective selection (Ming et al.)."""

import numpy as np
from scipy.spatial.distance import cdist

from metamoo.algorithms.nsga1 import GeneticOptimizer
from metamoo.algorithms.spea2 import SPEA2
from metamoo.algorithms.theta_dea import theta_ranks
from metamoo.core.prototype import Population
from metamoo.utils.pareto import dominance_matrix, front_indices
from metamoo.utils.ref_point import normalized_intercepts, simplex_design
from metamoo.utils.selection import normalize, unit


def mating_scores(f, cv):
    score = SPEA2.fitness(f, cv)[0]
    score[(cv == 0) | ~dominance_matrix(f).any(0)] = 0
    return score


class CMME(GeneticOptimizer):
    """Promote feasible and nondominated parents, then balance regions."""

    def post_initialization_hook(self):
        self.weights = simplex_design(self.problem.n_objs, self.pop_size)

    def regions(self, f):
        return np.dot(normalize(f), unit(self.weights).T).argmax(1)

    def scalar(self, f):
        labels = np.dot(f, unit(self.weights).T).argmax(1)
        return ((f - f.min(0)) / np.maximum(self.weights[labels], 1e-6)).max(1)

    def mating(self):
        f = self.pop.get_costs()
        s = mating_scores(f, self.pop.get_cv())
        regions = self.regions(f)
        density = np.bincount(regions)[regions]
        a, b = self.pairs(2 * len(f))
        left = np.where(s[a] == s[b], density[a] < density[b], s[a] < s[b])
        return np.where(left, a, b).reshape(2, -1)

    def select(self, f, cv):
        n = self.pop_size
        keep = np.flatnonzero(SPEA2.fitness(f, cv)[0] < 1)
        if len(keep) < n:
            rest = np.setdiff1d(np.arange(len(f)), keep)
            z = np.column_stack((cv[rest], self.scalar(f[rest])))
            ranked = [
                rest[row][np.argsort(cv[rest[row]], kind="stable")] for row in front_indices(z, n - len(keep))
            ]
            return np.concatenate([keep] + ranked)[:n]
        if len(keep) > n:
            rank = theta_ranks(normalized_intercepts(f[keep]), self.weights, 5)
            keep = keep[rank <= np.partition(rank, n - 1)[n - 1]]
        while len(keep) > n:
            regions = self.regions(f[keep])
            ids = np.flatnonzero(regions == np.bincount(regions).argmax())
            x = f[keep[ids]]
            d = cdist(x, x)
            np.fill_diagonal(d, np.inf)
            pair = np.array(np.unravel_index(d.argmin(), d.shape))
            drop = pair[self.scalar(x[pair]).argmax()]
            keep = np.delete(keep, ids[drop])
        return keep

    def evolve(self, epoch):
        pool = Population(self.pop.agents + self.children(*self.mating()))
        ids = self.select(pool.get_costs(), pool.get_cv())
        self.pop = Population([pool.agents[i] for i in ids])

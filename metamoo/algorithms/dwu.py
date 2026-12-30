"""Dominance-weighted uniformity (Moreira and Paquete)."""

import numpy as np
from scipy.spatial.distance import cdist

from metamoo.algorithms._cooperation import tournaments
from metamoo.algorithms.nsga1 import GeneticOptimizer
from metamoo.core.prototype import Population
from metamoo.utils.pareto import dominance_matrix, rank_agents


def weighted_distances(x, f):
    relation = dominance_matrix(f)
    strength = relation.T @ relation.sum(1)
    return cdist(x, x) / (1 + np.abs(strength[:, None] - strength))


def spread_pair(d, seed, n):
    seed = np.asarray(seed)
    initial = d[np.ix_(seed, seed)]
    np.fill_diagonal(initial, -np.inf)
    keep = list(seed[list(np.unravel_index(initial.argmax(), initial.shape))])
    nearest = d[keep].min(0)
    while len(keep) < n:
        nearest[keep] = -np.inf
        keep.append(nearest.argmax())
        nearest = np.minimum(nearest, d[keep[-1]])
    return keep


class DWU(GeneticOptimizer):
    """Greedy maximin replacement under dominance-weighted distances."""

    def evolve(self, epoch):
        n = self.pop_size
        parents = tournaments(self.generator, self.pop.get_cv(), 2 * n).reshape(2, n)
        pool = Population(self.pop.agents + self.children(*parents))
        fronts = rank_agents(pool.agents, n)
        seed = np.concatenate(fronts[:2]) if len(fronts[0]) == 1 else fronts[0]
        d = weighted_distances(pool.get_solutions(), pool.get_costs())
        self.pop = Population([pool.agents[i] for i in spread_pair(d, seed, n)])

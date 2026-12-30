"""Bi-goal evolution for many objectives."""

import numpy as np
from scipy.spatial.distance import cdist

from metamoo.algorithms.nsga1 import NSGA1
from metamoo.utils.pareto import front_indices
from metamoo.utils.selection import normalize


def goals(values, n, rng):
    x = normalize(values)
    proximity = x.sum(axis=1)
    sharing = np.maximum(0, 1 - cdist(x, x) * n ** (1 / x.shape[1]))
    np.fill_diagonal(sharing, 0.0)
    prefer = proximity[:, None] < proximity
    i, j = np.where(np.triu((proximity[:, None] == proximity) & (sharing > 0), 1))
    prefer[i, j] = rng.random(len(i)) < 0.5
    prefer[j, i] = ~prefer[i, j]
    return np.column_stack((proximity, np.linalg.norm(sharing * np.where(prefer, 0.5, 1.5), axis=1)))


class BiGE(NSGA1):
    """Use goal dominance in both mating and environmental selection."""

    def mating(self):
        g = goals(self.pop.get_costs(), self.pop_size, self.generator)
        a, b = self.pairs(2 * self.pop_size)
        wins = (g[b] <= g[a]).all(axis=1) & (g[b] < g[a]).any(axis=1)
        return np.where(wins, b, a).reshape(2, self.pop_size)

    def survivors(self, pool, fronts):
        chosen = [i for f in fronts[:-1] for i in f]
        last = np.asarray(fronts[-1])
        needed = self.pop_size - len(chosen)
        if len(last) > needed:
            x = np.array([pool[i].costs for i in last])
            order = front_indices(goals(x, self.pop_size, self.generator), needed)
            order[-1] = self.generator.permutation(order[-1])
            last = last[np.concatenate(order)[:needed]]
        return [pool[i] for i in chosen + last.tolist()]

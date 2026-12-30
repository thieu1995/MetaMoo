"""NSGA-II with a strengthened dominance relation."""

import numpy as np

from metamoo.algorithms._ranked import RankedGA, crowding_by_rank, peel
from metamoo.core.prototype import Population
from metamoo.utils.selection import angles


def strengthened(x):
    if len(x) == 1:
        return np.zeros((1, 1), bool)
    theta = angles(x, x)
    np.fill_diagonal(theta, np.inf)
    nearest = np.unique(theta.min(axis=1))
    cutoff = max(1e-12, nearest[min(len(nearest) - 1, (len(x) - 1) // 2)])
    np.fill_diagonal(theta, 0)
    radius = x.sum(axis=1)
    return radius[:, None] * np.maximum(1, theta / cutoff) < radius[None, :]


class NSGA2SDR(RankedGA):
    def select(self, pool, epoch):
        f = Population(pool).get_costs()
        if epoch == 0:
            self.ideal = f.min(axis=0)
            self.nadir = f.max(axis=0)
        else:
            self.ideal = np.minimum(self.ideal, f.min(axis=0))
            self.nadir = self.pop.get_costs()[self.ranks == 0].max(axis=0)
        span = self.nadir - self.ideal
        self.scale = span if span.min() > 0.05 * span.max() else np.ones_like(span)
        unique = np.unique(np.round((f - self.ideal) / self.scale, 6), axis=0, return_index=True)[1]
        if len(unique) >= self.pop_size and not any(a.cv for a in pool):
            pool = [pool[i] for i in sorted(unique)]
        super().select(pool, epoch)

    def ranking(self, f, epoch):
        x = (f - self.ideal) / self.scale
        return crowding_by_rank(x, peel(strengthened(x)))

"""Generic front modeling (Tian et al.)."""

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.distance import cdist

from metamoo.algorithms._ranked import RankedGA
from metamoo.algorithms.lmpfe import spread
from metamoo.core.prototype import Population
from metamoo.utils.pareto import rank_agents


def intersection(x, p, a):
    # One nonnegative root per nonzero ray. Work in log space for small exponents.
    ray = x / np.maximum(x.max(1, keepdims=True), 1e-30)
    log = np.log(np.maximum(ray, 1e-300))
    lo, hi = np.full((len(x), 1), -100.0), np.full((len(x), 1), 100.0)
    for _ in range(58):
        mid = (lo + hi) / 2
        inside = np.where(ray > 0, np.exp(np.minimum(50, p * (log + mid))) * a, 0).sum(1, keepdims=True) < 1
        lo, hi = np.where(inside, mid, lo), np.where(inside, hi, mid)
    return ray * np.exp(mid)


class GFMMOEA(RankedGA):
    """Fit sum(a_i * (f_i - ideal_i)**p_i) = 1 to elite points."""

    def __init__(self, epoch, pop_size, *, theta=0.2, frequency=0.1, **kwargs):
        super().__init__(epoch, pop_size, **kwargs)
        if not 0 <= theta <= 1 or not 0 <= frequency <= 1:
            raise ValueError("theta and frequency must be in [0, 1]")
        self.theta, self.period = theta, max(1, int(np.ceil(frequency * (epoch + 1))))

    def post_initialization_hook(self):
        self.ideal = self.pop.get_costs().min(0)
        self.p, self.a = np.ones((2, len(self.ideal)))
        super().post_initialization_hook()

    def select(self, pool, epoch):
        f = Population(pool).get_costs()
        self.ideal = np.minimum(self.ideal, f.min(0))
        if epoch and (epoch + 1) % self.period == 0:
            log = np.log(np.maximum(self.pop.get_costs()[self.ranks == 0] - self.ideal, 1e-12))

            def residual(params):
                p, a = np.split(params, 2)
                return np.exp(np.minimum(log * p, 60)) @ a - 1

            self.p, self.a = np.split(
                least_squares(residual, np.ones(log.shape[1] * 2), bounds=(0.001, np.inf), max_nfev=150).x, 2
            )
        fronts = rank_agents(pool, self.pop_size)
        ids = np.concatenate(fronts)
        ranks = np.repeat(np.arange(len(fronts)), list(map(len, fronts)))
        x = f[ids] - self.ideal
        y = intersection(x, self.p, self.a)
        proximity = np.linalg.norm(y, axis=1) - np.linalg.norm(x, axis=1)
        distances = cdist(y, y)
        np.fill_diagonal(distances, np.inf)
        first = x[ranks == 0]
        extreme = ((first**2).sum(1, keepdims=True) - first**2).argmin(0)
        keep = np.arange(len(x))
        while True:
            scores = self.theta * proximity[keep] + (1 - self.theta) * spread(distances[np.ix_(keep, keep)])
            if len(keep) <= self.pop_size:
                break
            last = np.flatnonzero(ranks[keep] == ranks.max())
            free = last[~np.isin(keep[last], extreme)]
            if len(free):
                last = free
            keep = np.delete(keep, last[scores[last].argmin()])
        self.pop = Population([pool[i] for i in ids[keep]])
        self.ranks, self.cv, self.scores = ranks[keep], self.pop.get_cv(), scores

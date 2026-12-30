"""Knee-driven evolutionary search (Zhang, Tian and Jin)."""

import numpy as np
from scipy.spatial.distance import cdist

from metamoo.algorithms.nsga1 import GeneticOptimizer
from metamoo.core.prototype import Population
from metamoo.utils.pareto import rank_agents


def weighted_distance(f):
    d = cdist(f, f)
    np.fill_diagonal(d, np.inf)
    nearest = np.sort(d, axis=1)[:, : min(3, len(d) - 1)]
    deviation = np.abs(nearest - nearest.mean(1, keepdims=True))
    weights = 1 / np.maximum(deviation, 1e-15)
    return (nearest * weights).sum(1) / weights.sum(1)


def knees(f, radius):
    n, m = f.shape
    if n <= m:
        return np.ones(n, bool), np.zeros(n)
    shifted = f - f.min(0)
    extremes = []
    for col in shifted.T:
        extremes.append(next(i for i in np.argsort(-col) if i not in extremes))
    normal = np.linalg.lstsq(shifted[extremes], np.ones(m), rcond=None)[0]
    length = np.linalg.norm(normal)
    distance = (1 - shifted @ normal) / length if length > 1e-15 else np.zeros(n)
    width = np.ptp(f, axis=0) * radius
    keep = np.zeros(n, bool)
    available = np.ones(n, bool)
    for i in np.argsort(-distance, kind="stable"):
        if available[i]:
            keep[i] = True
            available[np.all(np.abs(f - f[i]) <= width, axis=1)] = False
    return keep, distance


class KnEA(GeneticOptimizer):
    """Adaptive knee identification and weighted neighbor tournaments."""

    def __init__(self, epoch, pop_size, *, rate=0.5, **kwargs):
        super().__init__(epoch, pop_size, **kwargs)
        if not 0 < rate < 1:
            raise ValueError("rate must be in (0,1)")
        self.rate = rate

    def post_initialization_hook(self):
        self.state = {}
        self.knees = np.zeros(self.pop_size, bool)

    def mating(self):
        f, cv = self.pop.get_costs(), self.pop.get_cv()
        a, b = self.pairs(2 * self.pop_size)
        better = (f[a] < f[b]).any(1)
        worse = (f[a] > f[b]).any(1)
        density = weighted_distance(f)
        tie = np.where(self.knees[a] == self.knees[b], density[a] >= density[b], self.knees[a])
        win = np.where(cv[a] != cv[b], cv[a] < cv[b], np.where(better == worse, tie, better))
        return np.where(win, a, b).reshape(2, -1)

    def evolve(self, epoch):
        pool = self.pop.agents + self.children(*self.mating())
        f = Population(pool).get_costs()
        chosen = []
        flags = []
        for rank, front in enumerate(rank_agents(pool, self.pop_size)):
            r, t = self.state.get(rank, (1, 0))
            r = np.exp(np.clip(np.log(r) + (t / self.rate - 1) / f.shape[1], -32, 32))
            mask, depth = knees(f[front], r)
            self.state[rank] = (r, mask.mean())
            order = np.lexsort((-depth, ~mask))[: self.pop_size - len(chosen)]
            chosen.extend(pool[front[j]] for j in order)
            flags.extend(mask[order])
        self.pop = Population(chosen)
        self.knees = np.array(flags)

"""Coordinated selection for many objectives (He and Yen)."""

import numpy as np

from metamoo.algorithms.nsga1 import GeneticOptimizer
from metamoo.core.prototype import Population
from metamoo.utils.selection import angles


def angular_matrix(x):
    d = angles(x, x)
    np.fill_diagonal(d, np.inf)
    return d


def crowded_pair(distances):
    profiles = np.sort(distances, axis=1)
    first = np.lexsort(profiles[:, ::-1].T)[0]
    return first, distances[first].argmin()


class MaOEACSS(GeneticOptimizer):
    """Coordinate mating and survival with an angular crowding criterion."""

    def __init__(self, epoch, pop_size, *, threshold=0.0, **kwargs):
        super().__init__(epoch, pop_size, **kwargs)
        if not 0 <= threshold < np.inf:
            raise ValueError("threshold must be finite and nonnegative")
        self.threshold = threshold

    def post_initialization_hook(self):
        self.ideal = self.pop.get_costs().min(0)

    def mating(self):
        f = self.pop.get_costs()
        x = f - self.ideal
        base = x if (f < 0).any() else f
        w = base / np.maximum(base.sum(1, keepdims=True), 1e-12)
        score = (x / np.maximum(w, 1e-6)).max(1)
        nearest = angular_matrix(x).min(1)
        a, b = self.pairs(2 * self.pop_size)
        left = (score[a] < score[b]) & (nearest[a] > nearest[b])
        right = (score[b] < score[a]) & (nearest[b] > nearest[a])
        preferred = np.where(left | (~right & (self.generator.random(len(a)) < 0.5)), a, b)
        rank = score.argsort().argsort() + 1
        accept = self.generator.random(len(a)) < 1.0002 - rank[preferred] / len(f)
        return np.where(accept, preferred, self.generator.integers(len(f), size=len(a))).reshape(2, -1)

    def evolve(self, epoch):
        pool = Population(self.pop.agents + self.children(*self.mating()))
        f = pool.get_costs()
        self.ideal = np.minimum(self.ideal, f.min(0))
        d = angular_matrix(f - self.ideal)
        norm = np.linalg.norm(f - self.ideal, axis=1)
        cv = pool.get_cv()
        keep = np.arange(len(f))
        while len(keep) > self.pop_size:
            if cv[keep].max() > 0:
                drop = cv[keep].argmax()
            else:
                a, b = crowded_pair(d[np.ix_(keep, keep)])
                drop = b if norm[keep[b]] > norm[keep[a]] + self.threshold else a
            keep = np.delete(keep, drop)
        self.pop = Population([pool.agents[i] for i in keep])

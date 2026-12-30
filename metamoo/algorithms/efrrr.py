"""Ensemble fitness ranking with ranking restriction (Yuan et al.)."""

import numpy as np

from metamoo.algorithms._ranked import RankedGA
from metamoo.utils.ref_point import intercept_scale, simplex_design
from metamoo.utils.selection import unit


def restricted_ranks(x, weights, k):
    nearest = np.argsort(-np.dot(x, unit(weights).T), axis=1, kind="stable")[:, :k]
    score = np.max(x[:, None, :] / np.maximum(weights[nearest], 1e-6), axis=2)
    rows = np.repeat(np.arange(len(x)), k)
    tasks = nearest.ravel()
    order = np.lexsort((score.ravel(), tasks))
    first = np.cumsum(np.bincount(tasks)) - np.bincount(tasks)
    rank = np.arange(len(order)) - first[tasks[order]]
    best = np.full(len(x), len(x))
    np.minimum.at(best, rows[order], rank)
    return best


class EFRRR(RankedGA):
    """Compete by Tchebycheff value on a fixed number of nearby rays."""

    def __init__(self, epoch, pop_size, *, neighbors=2, **kwargs):
        super().__init__(epoch, pop_size, **kwargs)
        if not isinstance(neighbors, int) or not 1 <= neighbors <= pop_size:
            raise ValueError("neighbors must be between 1 and pop_size")
        self.neighbors = neighbors

    def post_initialization_hook(self):
        self.weights = simplex_design(self.problem.n_objs, self.pop_size)
        self.ideal = self.upper = None
        super().post_initialization_hook()

    def ranking(self, f, epoch):
        self.ideal = f.min(0) if self.ideal is None else np.minimum(self.ideal, f.min(0))
        prior = f.max(0) if self.upper is None else self.upper
        span = intercept_scale(f, self.ideal, prior - self.ideal)
        self.upper = self.ideal + span
        ranks = restricted_ranks((f - self.ideal) / span, self.weights, self.neighbors)
        return ranks, self.generator.random(len(f))

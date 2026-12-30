"""Improved decomposition-based evolutionary algorithm."""

import numpy as np

from metamoo.algorithms.nsga1 import GeneticOptimizer
from metamoo.utils.ref_point import simplex_design
from metamoo.utils.selection import unit


def axis_scale(x):
    """Fit a plane through distinct extremes of the axial and minimum-cost candidates."""
    residual = np.sum(x * x, axis=1, keepdims=True) - x * x
    candidates = np.r_[x.argmin(axis=0), residual.argmin(axis=0)]
    extreme = np.unique(candidates[x[candidates].argmax(axis=0)])
    span = x.max(axis=0)
    if len(extreme) == x.shape[1]:
        try:
            inv = np.linalg.solve(x[extreme], np.ones(len(extreme)))
            if np.all(inv > np.finfo(float).tiny) and np.isfinite(inv).all():
                return 1 / inv
        except np.linalg.LinAlgError:
            pass
    return np.where(span > 0, span, 1.0)


def distances(x, w):
    along = np.sum(x * w, axis=1)
    return along, np.linalg.norm(x - along[:, None] * w, axis=1)


class IDBEA(GeneticOptimizer):
    def __init__(self, *args, ref_dirs=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.ref_dirs = ref_dirs

    def post_initialization_hook(self):
        self.directions = unit(simplex_design(self.problem.n_objs, self.pop_size, self.ref_dirs))
        self.ideal = self.pop.get_costs().min(axis=0)

    def offer(self, child):
        f = self.pop.get_costs()
        cv = self.pop.get_cv()
        if np.any(np.all(f[cv == 0] <= child.costs, axis=1)):
            return
        self.ideal = np.minimum(self.ideal, child.costs)
        scale = axis_scale(f - self.ideal)
        a, b = distances((f - self.ideal) / scale, self.directions)
        c, d = distances((child.costs - self.ideal) / scale, self.directions)
        cutoff = cv.mean() * np.mean(cv == 0)
        better = (d < b) | ((d == b) & (c < a))
        compare = (cv == child.cv) | ((cv < cutoff) & (child.cv < cutoff))
        eligible = np.flatnonzero(np.where(compare, better, child.cv < cv))
        if len(eligible):
            self.pop.agents[self.generator.choice(eligible)] = child

    def evolve(self, epoch):
        for i in range(self.pop_size):
            a, b = self.pop.agents[i], self.pop.agents[self.generator.integers(self.pop_size)]
            self.offer(self.offspring([a, b]))

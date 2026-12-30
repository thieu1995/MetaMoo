"""Theta dominance for many-objective optimization."""

import numpy as np

from metamoo.algorithms.nsga1 import NSGA1
from metamoo.utils.ref_point import associate_with_reference_points, intercept_scale, simplex_design
from metamoo.utils.selection import unit


def theta_ranks(x, w, theta):
    labels, d = associate_with_reference_points(x, w)
    projection = np.sum(x * unit(w)[labels], axis=1)
    penalty = np.where((w > 1e-4).sum(axis=1) == 1, 1e6, theta)
    score = projection + penalty[labels] * d
    ranks = np.empty(len(x), int)
    for label in np.unique(labels):
        members = np.flatnonzero(labels == label)
        ranks[members[score[members].argsort(kind="stable")]] = np.arange(len(members))
    return ranks


class ThetaDEA(NSGA1):
    """Use separate within-cluster dominance levels after Pareto filtering."""

    def __init__(self, epoch, pop_size, *, theta=5.0, ref_dirs=None, **kwargs):
        super().__init__(epoch, pop_size, **kwargs)
        if not 0 <= theta < np.inf:
            raise ValueError("theta must be nonnegative and finite")
        self.theta, self.ref_dirs = theta, ref_dirs

    def post_initialization_hook(self):
        x = self.pop.get_costs()
        self.ideal, self.nadir = x.min(axis=0), x.max(axis=0)
        self.weights = simplex_design(x.shape[1], self.pop_size, self.ref_dirs)

    def survivors(self, pool, fronts):
        ids = np.concatenate(fronts)
        x = np.array([pool[i].costs for i in ids])
        self.ideal = np.minimum(self.ideal, x.min(axis=0))
        span = intercept_scale(x, self.ideal, self.nadir - self.ideal)
        self.nadir = self.ideal + span
        ranks = theta_ranks((x - self.ideal) / span, self.weights, self.theta)
        order = np.lexsort((self.generator.random(len(ids)), ranks))
        return [pool[i] for i in ids[order[: self.pop_size]]]

"""Hyper-dominance evolutionary algorithm (Liu et al.)."""

import numpy as np

from metamoo.algorithms.nsga1 import GeneticOptimizer
from metamoo.core.prototype import Population
from metamoo.utils.ref_point import simplex_design
from metamoo.utils.selection import angles


def degree(f):
    delta = f[:, None, :] - f
    loss = delta.max(2)
    return np.divide(-delta.min(2), loss, out=np.full(loss.shape, np.inf), where=loss > 0).min(1)


class HEA(GeneticOptimizer):
    """Hyper-dominance selection with an increasing acceptance threshold."""

    def __init__(self, epoch, pop_size, *, max_threshold=0.05, **kwargs):
        super().__init__(epoch, pop_size, **kwargs)
        if not 0 <= max_threshold <= 1:
            raise ValueError("max_threshold must be in [0,1]")
        self.max_threshold = max_threshold

    def post_initialization_hook(self):
        f = self.pop.get_costs()
        self.ideal, self.nadir = f.min(0), f.max(0)
        self.dirs = simplex_design(f.shape[1], self.pop_size)
        self.hd = np.zeros(self.pop_size)

    def evolve(self, epoch):
        n = self.pop_size
        other = self.generator.integers(n, size=n)
        cv = self.pop.get_cv()
        better = (cv[other] < cv) | ((cv == cv[other]) & (self.hd[other] > self.hd))
        parents = self.generator.permutation(np.where(better, other, np.arange(n)))
        pool = Population(self.pop.agents + self.children(parents, np.roll(parents, 1)))
        f, cv = pool.get_costs(), pool.get_cv()
        self.ideal = np.minimum(f.min(0), self.ideal)
        hd = degree((f - self.ideal) / np.maximum(self.nadir - self.ideal, 1e-6))
        _, unique = np.unique(f, axis=0, return_index=True)
        accept = np.zeros(len(f), bool)
        accept[unique] = True
        accept &= (cv == cv.min()) & (hd >= self.max_threshold * (epoch - 1) / (self.epoch + 1))
        ids = np.flatnonzero(accept)
        covered = np.zeros(len(f), bool)
        if len(ids):
            self.nadir = f[ids].max(0)
            x = (f[ids] - self.ideal) / np.maximum(self.nadir - self.ideal, 1e-6)
            covered[ids[angles(x, self.dirs).argmin(0)]] = True
        keep = np.lexsort((-hd, ~accept, ~covered, cv))[:n]
        self.hd = hd[keep]
        self.pop = Population([pool.agents[i] for i in keep])

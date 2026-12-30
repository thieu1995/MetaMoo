"""Directional diversity and favorable convergence (Cheng et al.)."""

import numpy as np
from scipy.spatial.distance import cdist

from metamoo.algorithms._split import SplitFrontGA
from metamoo.utils.ref_point import normalized_intercepts


def favorable(f, ideal):
    gap = np.maximum(f - ideal, 0)
    return np.maximum(1e-6, 1 / (1 / np.maximum(gap, 1e-15)).sum(axis=1))


class MaOEADDFC(SplitFrontGA):
    """Directional density shortlist with reciprocal FC selection."""

    def __init__(self, epoch, pop_size, *, neighbors=5, shortlist=3, **kwargs):
        super().__init__(epoch, pop_size, **kwargs)
        if not all(isinstance(i, int) and i > 0 for i in (neighbors, shortlist)):
            raise ValueError("neighbors and shortlist must be positive integers")
        self.neighbors, self.shortlist = neighbors, shortlist

    def mating(self):
        f = self.pop.get_costs()
        cv = self.pop.get_cv()
        a, b = self.pairs(2 * self.pop_size)
        fc = favorable(f, self.ideal)
        left = (f[a] < f[b]).any(axis=1)
        right = (f[b] < f[a]).any(axis=1)
        win = np.where(left == right, fc[a] <= fc[b], left)
        return np.where(np.where(cv[a] == cv[b], win, cv[a] < cv[b]), a, b).reshape(2, -1)

    def split(self, f, accepted, size):
        fc = favorable(f, self.ideal)
        directions = normalized_intercepts(f)
        directions /= np.maximum(directions.sum(1, keepdims=True), 1e-15)
        d = cdist(directions, directions)
        np.fill_diagonal(d, np.inf)
        selected = np.arange(len(f)) < accepted
        for _ in range(size):
            active = np.flatnonzero(~selected)
            neighbors = d[active][:, selected] if selected.any() else d[active]
            density = (1 / np.maximum(np.sort(neighbors, axis=1)[:, : self.neighbors], 1e-15)).sum(1)
            group = active[density.argsort(kind="stable")[: self.shortlist]]
            weights = 1 / (fc[group] + 1e-6)
            selected[self.generator.choice(group, p=weights / weights.sum())] = True
        return np.flatnonzero(selected)[accepted:]

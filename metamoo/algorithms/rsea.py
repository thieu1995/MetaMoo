"""Radial space division (He et al.)."""

import numpy as np
from scipy.spatial.distance import cdist

from metamoo.algorithms._cooperation import tournaments
from metamoo.algorithms._split import SplitFrontGA
from metamoo.utils.pareto import front_indices
from metamoo.utils.selection import normalize


def radar(x, divisions):
    phase = 2 * np.pi * np.arange(x.shape[1]) / x.shape[1]
    anchors = np.column_stack((np.cos(phase), np.sin(phase)))
    locations = 0.5 + 0.5 * x @ anchors / np.maximum(x.sum(1, keepdims=True), 1e-15)
    cells = np.minimum((normalize(locations) * divisions).astype(int), divisions - 1)
    return np.unique(cells, axis=0, return_inverse=True)[1].ravel(), locations


class RSEA(SplitFrontGA):
    """Prefer underrepresented regions in a planar radial projection."""

    def pre_evolve_hook(self, epoch):
        f = self.pop.get_costs()
        self.upper = f[front_indices(f, 1)[0]].max(0)
        self.factor = self.problem.n_objs * (1 - (epoch / self.epoch) ** 2)
        self.divisions = int(np.ceil(np.sqrt(self.pop_size)))

    def scaled(self, f):
        span = self.upper - self.ideal
        return (f - self.ideal) / np.where(span > 0, span, 1)

    def mating(self):
        x = self.scaled(self.pop.get_costs())
        labels, _ = radar(x, self.divisions)
        norm = np.linalg.norm(x, axis=1)
        counts = np.bincount(labels)
        regions = [np.flatnonzero(labels == j) for j in range(len(counts))]
        winners = tournaments(self.generator, counts, 2 * len(x))
        a, b = np.array([self.generator.choice(regions[j], 2) for j in winners]).T
        return np.where(norm[a] < norm[b], a, b).reshape(2, -1)

    def split(self, f, accepted, size):
        x = self.scaled(f)
        labels, loc = radar(x, self.divisions)
        norm = np.linalg.norm(x, axis=1)
        extreme = np.argmin(norm[:, None] ** 2 - x**2, axis=0)
        chosen = np.arange(len(f)) < accepted
        for i in extreme:
            if chosen.sum() < accepted + size:
                chosen[i] = True
        norm /= max(norm.max(), 1e-15)
        d = cdist(loc, loc)
        while chosen.sum() < accepted + size:
            ids = np.flatnonzero(~chosen)
            crowd = np.bincount(labels[chosen], minlength=labels.max() + 1)[labels[ids]]
            ids = ids[crowd == crowd.min()]
            score = self.factor * norm[ids] - d[ids][:, chosen].min(1)
            chosen[ids[score.argmin()]] = True
        return np.flatnonzero(chosen)[accepted:]

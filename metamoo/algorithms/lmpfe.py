"""Local model-based Pareto front estimation (Tian et al.)."""

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist

from metamoo.algorithms._ranked import RankedGA
from metamoo.core.prototype import Population
from metamoo.utils.pareto import front_indices, rank_agents
from metamoo.utils.selection import normalize


def partition(x, k):
    d = cdist(x, x)
    np.fill_diagonal(d, np.inf)
    count, labels = connected_components(d <= d.min(1).max(), directed=False)
    groups = [np.flatnonzero(labels == i) for i in range(count)]
    while len(groups) > k:
        small = groups.pop(np.argmin(list(map(len, groups))))
        centers = [x[g].mean(0) for g in groups]
        destination = cdist(x[small], centers).argmin(1)
        groups = [np.r_[g, small[destination == i]] for i, g in enumerate(groups)]
    while len(groups) < k:
        candidates = [i for i, g in enumerate(groups) if np.ptp(x[g], axis=0).max() > 0]
        if not candidates:
            break
        ids = groups.pop(max(candidates, key=lambda i: len(groups[i])))
        a = cdist(x[ids[:1]], x[ids]).argmax()
        b = cdist(x[ids[[a]]], x[ids]).argmax()
        left = cdist(x[ids], x[ids[[a, b]]]).argmin(1) == 0
        groups.extend([ids[left], ids[~left]])
    centers = np.array([x[g].mean(0) for g in groups])
    radii = np.array([np.linalg.norm(x[g] - c, axis=1).max() for g, c in zip(groups, centers)])
    return centers, radii


def allocate(x, centers, radii):
    distance = cdist(x, centers)
    covered = distance <= radii
    return np.where(covered.any(1), np.where(covered, distance, np.inf).argmin(1), distance.argmin(1))


def project(x, p):
    """Solve sum((r*x)**p) = 1 for each nonzero ray, on a bounded interval."""
    ray = x / np.maximum(x.max(1, keepdims=True), 1e-15)
    lo, hi = np.zeros((len(x), 1)), np.ones((len(x), 1))
    for _ in range(48):
        mid = (lo + hi) / 2
        inside = ((mid * ray) ** p).sum(1, keepdims=True) <= 1
        lo, hi = np.where(inside, mid, lo), np.where(inside, hi, mid)
    return mid * ray


def spread(d):
    nearest = np.sort(d, axis=1)[:, : min(2, len(d) - 1)]
    return nearest @ np.array([1, 0.1])[: nearest.shape[1]]


class LMPFE(RankedGA):
    """Adaptive local models with power-law exponents per objective."""

    def __init__(self, epoch, pop_size, *, regions=5, frequency=0.1, **kwargs):
        super().__init__(epoch, pop_size, **kwargs)
        if not isinstance(regions, int) or regions < 1 or not 0 <= frequency <= 1:
            raise ValueError("Use positive regions and frequency in [0,1]")
        self.regions, self.period = regions, max(1, int(np.ceil(frequency * (epoch + 1))))

    def fit(self, x, initial=False):
        self.centers, self.radii = partition(x, self.regions)
        self.powers = np.ones_like(self.centers)
        if initial:
            return
        labels = allocate(x, self.centers, self.radii)
        for j, c in enumerate(self.centers):
            ids = np.flatnonzero(labels == j)
            if not len(ids):
                continue
            fronts = front_indices(x[ids])
            ids = ids[np.concatenate(fronts[:-1] or fronts)]
            if len(ids) <= x.shape[1]:
                ids = np.linalg.norm(x - c, axis=1).argsort()[: x.shape[1] + 1]
            data = np.maximum(x[ids], 1e-12)
            self.powers[j] = least_squares(
                lambda p: (data**p).sum(1) - 1, self.powers[j], bounds=(0.001, 100), max_nfev=100
            ).x

    def post_initialization_hook(self):
        self.theta = 0.8
        self.means = None
        self.fit(normalize(self.pop.get_costs()), True)
        self.select(self.pop.agents, 0)

    def select(self, pool, epoch):
        if epoch and (epoch + 1) % self.period == 0:
            self.fit(normalize(self.pop.get_costs()))
        fronts = rank_agents(pool, self.pop_size)
        ids = np.concatenate(fronts)
        ranks = np.repeat(np.arange(len(fronts)), list(map(len, fronts)))
        x = normalize(np.array([pool[i].costs for i in ids]))
        y = project(x, self.powers[allocate(x, self.centers, self.radii)])
        app = (y - x).min(1)
        d = cdist(y, y, "chebyshev")
        np.fill_diagonal(d, np.inf)
        first = x[ranks == 0]
        extreme = np.unique(((first**2).sum(1, keepdims=True) - first**2).argmin(0))
        keep = np.arange(len(ids))
        while len(keep) > self.pop_size:
            score = self.theta * spread(d[np.ix_(keep, keep)]) + (1 - self.theta) * app[keep]
            last = np.flatnonzero(ranks[keep] == ranks.max())
            available = last[~np.isin(keep[last], extreme)]
            if len(available):
                last = available
            keep = np.delete(keep, last[score[last].argmin()])
        crowd = spread(d[np.ix_(keep, keep)])
        means = np.array([app[keep].mean(), crowd.mean()])
        if self.means is not None:
            a, b = np.abs(means - self.means) / np.maximum(np.abs(self.means), 1e-12)
            self.theta = 1 - np.exp(-np.exp(np.clip(a - b, -40, 40)))
        self.means = means
        self.pop = Population([pool[i] for i in ids[keep]])
        self.ranks, self.cv = ranks[keep], self.pop.get_cv()
        self.scores = self.theta * crowd + (1 - self.theta) * app[keep]

"""Hybrid hierarchical clustering over sparse supports (Ding et al.)."""

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import expit

from metamoo.algorithms._cooperation import tournaments
from metamoo.algorithms._ranked import scores_from_fronts
from metamoo.algorithms.sparseea import SparseEA
from metamoo.core.prototype import Population
from metamoo.utils.pareto import rank_agents


def overlap(u, v):
    return (u & v).sum() / max(1, min(u.sum(), v.sum()))


def split(mask, front):
    seeds = mask[front]
    d = cdist(seeds, seeds, "hamming")
    i, j = np.unravel_index(d.argmax(), d.shape)
    if d[i, j] > 0.05 and overlap(seeds[i], seeds[j]) <= 0.5:
        labels = cdist(mask, seeds[[i, j]], "hamming").argmin(1)
        if np.bincount(labels, minlength=2).min() >= 2:
            return [np.flatnonzero(labels == k) for k in range(2)]
    return [np.arange(len(mask))]


def guidance(mask):
    k = int(np.ceil(0.1 * len(mask)))
    near = cdist(mask, mask, "hamming").argsort(1)[:, :k]
    return 0.5 * (mask.mean(0) + mask[near].mean((0, 1)))


class HHCMMEA(SparseEA):
    def __init__(self, *args, min_group=50, interval=10, **kwargs):
        super().__init__(*args, **kwargs)
        if not (isinstance(min_group, int) and min_group >= 4 and isinstance(interval, int) and interval > 0):
            raise ValueError("min_group >= 4 and interval >= 1 required")
        self.min_group, self.interval = min_group, interval

    def post_initialization_hook(self):
        self.groups = [self.pop.agents]
        self.genes = dict(zip(self.pop.agents, zip(self.values, self.mask)))
        self.guides = [self.guide(self.pop.agents)]

    def masks(self, group):
        return np.array([self.genes[a][1] for a in group])

    def guide(self, group):
        return guidance(self.masks(group)[rank_agents(group, 1)[0]])

    def cluster(self):
        parts = []
        for group in self.groups:
            if len(group) >= self.min_group:
                for ids in split(self.masks(group), rank_agents(group, 1)[0]):
                    parts.append([group[i] for i in ids])
            else:
                parts.append(group)
        self.groups = []
        self.guides = []
        for group in parts:
            v = self.guide(group)
            for i, other in enumerate(self.guides):
                if overlap(v >= 0.5, other >= 0.5) > 0.7:
                    self.groups[i].extend(group)
                    self.guides[i] = self.guide(self.groups[i])
                    break
            else:
                self.groups.append(group)
                self.guides.append(v)

    def evolve(self, epoch):
        if epoch % self.interval == 0:
            self.cluster()
        rng = self.generator
        for i, group in enumerate(self.groups):
            v = self.guides[i] = 0.9 * self.guides[i] + 0.1 * self.guide(group)
            n = len(group)
            rank, crowd = scores_from_fronts(Population(group).get_costs(), rank_agents(group))
            a, b = tournaments(rng, np.lexsort((-crowd, rank)).argsort(), 2 * n).reshape(2, n)
            values, mask = map(np.array, zip(*(self.genes[agent] for agent in group)))
            dec, _ = self.vary(values[a], values[b])
            child = mask[a].copy()
            if len(self.groups) > 1 and v.max() >= 0.5:
                child = np.where(child != mask[b], rng.random(child.shape) < expit(v), child)
                if rng.random() < epoch / self.epoch:
                    change = rng.random(child.shape) < 1 / len(v)
                    child = np.where(change, rng.random(child.shape) < v, child)
                else:
                    for row in child:
                        ids = rng.choice(len(v), 2)
                        j = ids[np.argmin(np.where(row[ids], v[ids], 1 - v[ids]))]
                        row[j] = ~row[j]
            else:
                for row, other in zip(child, mask[b]):
                    self.flip(row, row != other)
                    self.flip(row, np.ones_like(row))
            kids = self.make_agents(dec * child)
            self.genes.update(zip(kids, zip(dec, child)))
            pool = group + kids
            rank, crowd = scores_from_fronts(Population(pool).get_costs(), rank_agents(pool))
            competitors = np.zeros(len(v), bool)
            for j, other in enumerate(self.guides):
                if i != j:
                    competitors |= other > 0.5
            conflicts = self.masks(pool) @ competitors.astype(int)
            self.groups[i] = [pool[j] for j in np.lexsort((-crowd, conflicts, rank))[:n]]
        self.pop = Population([a for group in self.groups for a in group])
        self.genes = {a: self.genes[a] for a in self.pop.agents}
        self.values, self.mask = map(np.array, zip(*self.genes.values()))

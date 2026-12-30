"""Archive-guided weight addition and deletion (Li and Yao)."""

import math

import numpy as np
from scipy.spatial.distance import cdist

from metamoo.algorithms.moead import LimitedMOEAD, aggregate
from metamoo.core.prototype import Population
from metamoo.utils.pareto import rank_agents
from metamoo.utils.selection import normalize


def crowding_subset(values, n):
    """Remove the largest crowding degree under a fixed k-neighbor radius."""
    ids = np.arange(len(values))
    if len(ids) <= n:
        return ids
    x = normalize(values)
    d = cdist(x, x)
    np.fill_diagonal(d, np.inf)
    k = min(x.shape[1], len(x) - 1) - 1
    radius = np.median(np.partition(d, k, axis=1)[:, k])
    ratios = np.minimum(1, d / max(radius, 1e-12))
    while len(ids) > n:
        worst = ratios[np.ix_(ids, ids)].prod(axis=1).argmin()
        ids = np.delete(ids, worst)
    return ids


def trim_weights(values, w, ideal, n):
    keep = np.arange(len(values))
    score = aggregate(values, w, ideal, "inverse")
    while len(keep) > n:
        _, labels, counts = np.unique(values[keep], axis=0, return_inverse=True, return_counts=True)
        if counts.max() == 1:
            return keep[crowding_subset(values[keep], n)]
        candidates = np.flatnonzero(counts[labels.ravel()] == counts.max())
        keep = np.delete(keep, candidates[score[keep[candidates]].argmax()])
    return keep


def better(left, right, weight, ideal):
    a = aggregate(left, weight, ideal, "inverse")
    b = aggregate(right, weight, ideal, "inverse")
    return (a < b) | ((a == b) & (np.sum(left, axis=-1) < np.sum(right, axis=-1)))


class AdaW(LimitedMOEAD):
    """Inverse Tchebycheff decomposition with changing direction sets."""

    batch_variation = True

    def __init__(self, epoch, pop_size, *, max_replacements=1, **kwargs):
        super().__init__(epoch, pop_size, aggregation="inverse", max_replacements=max_replacements, **kwargs)
        self.period = math.ceil(0.05 * epoch)

    def maintain(self, agents):
        first = rank_agents(agents, limit=1)[0]
        unique = {tuple(agents[j].costs): agents[j] for j in first}
        pool = list(unique.values())
        return [pool[j] for j in crowding_subset(np.array(list(unique)), 2 * self.pop_size)]

    def post_initialization_hook(self):
        super().post_initialization_hook()
        self.external = self.maintain(self.pop.agents)
        self.additions = 0

    def uncovered(self):
        if len(self.external) < 2:
            return []
        values = np.array([a.costs for a in self.external])
        span = np.ptp(values, axis=0)
        current = (self.costs - values.min(axis=0)) / np.where(span > 0, span, 1)
        x = normalize(values)
        d = cdist(x, x)
        np.fill_diagonal(d, np.inf)
        radius = np.median(d.min(axis=1))
        return np.flatnonzero(cdist(x, current).min(axis=1) >= radius)

    def adapt(self):
        agents = list(self.pop.agents)
        values = self.costs.copy()
        weights = self.weights
        for i in self.uncovered():
            agent = self.external[i]
            point = agent.costs
            delta = np.maximum(point - self.ideal, 1e-12)
            w = delta / delta.sum()
            neighbors = np.linalg.norm(weights - w, axis=1).argsort(kind="stable")[: self.n_neighbors]
            if not better(point, values[neighbors], w, self.ideal).all():
                continue
            self.additions += 1
            improve = better(point, values[neighbors], weights[neighbors], self.ideal)
            for j in neighbors[improve]:
                values[j] = point
                agents[j] = agent.copy()
            agents.append(agent.copy())
            values = np.vstack((values, point))
            weights = np.vstack((weights, w))
        keep = trim_weights(values, weights, self.ideal, self.pop_size)
        self.set_weights(weights[keep])
        self.costs = values[keep]
        self.pop = Population([agents[j] for j in keep])

    def evolve(self, epoch):
        children = []
        for i in range(self.pop_size):
            indices = self.mating_pool(i)
            child = self.propose(i, indices)
            self.offer(child, indices)
            children.append(child)
        self.update_archive(children)
        self.external = self.maintain(self.external + children)
        if epoch % self.period == 0 and epoch < 0.9 * self.epoch:
            self.adapt()

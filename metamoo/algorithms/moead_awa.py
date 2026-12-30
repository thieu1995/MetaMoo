"""Adaptive weight adjustment for MOEA/D."""

import math

import numpy as np
from scipy.spatial.distance import cdist

from metamoo.algorithms.moead import MOEAD, aggregate
from metamoo.algorithms.moead_dra import MOEADDRA
from metamoo.core.prototype import Population
from metamoo.utils.pareto import rank_agents


def reciprocal_weights(vectors):
    w = 1 / np.maximum(np.abs(vectors), 1e-6)
    return w / w.sum(axis=1, keepdims=True)


def sparsity(distances, dimensions):
    """Product of distances to the closest neighbors, excluding a masked diagonal."""
    k = min(dimensions, distances.shape[1])
    return np.prod(np.partition(distances, k - 1, axis=1)[:, :k], axis=1)


def sparse_subset(values, size, k=None):
    distance = cdist(values, values)
    np.fill_diagonal(distance, np.inf)
    keep = np.arange(len(values))
    while len(keep) > size:
        score = sparsity(distance[np.ix_(keep, keep)], min(k or values.shape[1], len(keep) - 1))
        keep = np.delete(keep, score.argmin())
    return keep


def sparse_front(agents, capacity, k=None):
    first = rank_agents(agents, limit=1)[0]
    unique = {tuple(agents[j].costs): agents[j] for j in first}
    pool = list(unique.values())
    if len(pool) > capacity:
        keep = sparse_subset(np.array(list(unique)), capacity, k)
        pool = [pool[j] for j in keep]
    return pool


def fill_gaps(values, options, count, k=None):
    """Greedily place a candidate far from its nearest selected neighbors."""
    points = np.vstack((values, options))
    distances = cdist(options, points)
    chosen = []
    active = list(range(len(values)))
    for _ in range(count):
        scores = sparsity(distances[:, active], k or points.shape[1])
        scores[chosen] = -1
        j = scores.argmax()
        chosen.append(j)
        active.append(len(values) + j)
    return np.array(chosen, dtype=int)


class MOEADAWA(MOEADDRA):
    """DRA with genetic variation and periodically relocated subproblems."""

    batch_variation = True

    def __init__(self, epoch, pop_size, *, rate=0.05, start=0.8, period=100, **kwargs):
        super().__init__(epoch, pop_size, **kwargs)
        if not (0 < rate < 1 and 0 <= start <= 1 and isinstance(period, int) and period > 0):
            raise ValueError("Invalid weight adjustment schedule")
        if self.aggregation != "tchebycheff":
            raise ValueError("AWA requires Tchebycheff aggregation")
        self.rate, self.start, self.period = rate, start, period

    def initial_weights(self):
        return reciprocal_weights(super().initial_weights())

    def post_initialization_hook(self):
        super().post_initialization_hook()
        self.external = []
        self.last_change = self.adjustments = 0

    def propose(self, i, indices):
        return MOEAD.propose(self, i, indices)

    def redistribute(self):
        pool = self.pop.agents + self.external
        values = np.array([a.costs for a in pool])
        fitness = aggregate(values[:, None, :], self.weights, self.ideal)
        best = fitness.argmin(axis=0)
        count = min(math.ceil(self.rate * self.pop_size), len(self.external), self.pop_size - 1)
        keep = sparse_subset(values[best], self.pop_size - count)
        old = best[keep]
        new = self.pop_size + fill_gaps(values[old], values[self.pop_size :], count)
        chosen = np.concatenate((old, new))
        self.pop = Population([pool[j].copy() for j in chosen])
        self.costs = values[chosen]
        self.set_weights(np.vstack((self.weights[keep], reciprocal_weights(values[new] - self.ideal))))
        self.utility = np.r_[self.utility[keep], np.ones(count)]
        self.visits = np.r_[self.visits[keep], np.zeros(count, int)]
        self.previous = self.scalarize(self.costs, np.arange(self.pop_size))
        self.last_change = self.tick
        self.adjustments += 1

    def evolve(self, epoch):
        children = []
        for i in self.subproblems(epoch):
            indices = self.mating_pool(i)
            child = self.propose(i, indices)
            self.offer(child, indices)
            children.append(child)
        self.update_archive(children)
        if epoch >= self.epoch * self.start:
            self.external = sparse_front(
                (self.external or self.pop.agents) + children, math.ceil(1.5 * self.pop_size)
            )
            if self.tick - self.last_change >= self.period:
                self.redistribute()

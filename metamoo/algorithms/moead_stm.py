"""Stable matching between subproblems and candidate solutions."""

from collections import deque

import numpy as np

from metamoo.algorithms.moead_dra import MOEADDRA
from metamoo.core.prototype import Population
from metamoo.utils.selection import unit


def stable_assignment(scores, distances):
    """Subproblems propose in order of increasing score. Candidates prefer smaller distances."""
    n, m = scores.shape
    if m < n or distances.shape != (m, n):
        raise ValueError("Need at least one candidate per direction and transposed preference shapes")
    proposals = scores.argsort(axis=1, kind="stable")
    cursor = np.zeros(n, int)
    owner = np.full(m, -1, int)
    match = np.full(n, -1, int)
    queue = deque(range(n))
    while queue:
        i = queue.popleft()
        j = proposals[i, cursor[i]]
        cursor[i] += 1
        k = owner[j]
        if k < 0 or distances[j, i] < distances[j, k]:
            owner[j] = i
            match[i] = j
            if k >= 0:
                queue.append(k)
        else:
            queue.append(i)
    return match


class MOEADSTM(MOEADDRA):
    """Stable environmental selection after each resource allocation round."""

    def __init__(self, epoch, pop_size, *, n_neighbors=None, aggregation="inverse", **kwargs):
        if pop_size < 3 or (n_neighbors is not None and n_neighbors < 3):
            raise ValueError("Need at least three parents")
        if n_neighbors is None:
            n_neighbors = max(3, (pop_size + 9) // 10)
        super().__init__(epoch, pop_size, n_neighbors=n_neighbors, aggregation=aggregation, **kwargs)

    def propose(self, i, indices):
        base, a, b = [self.pop.agents[j].solution for j in indices[:3]]
        return self.make_agent(self.perturb(self.differential(base, a, b)))

    def match(self, values):
        span = self.costs.max(axis=0) - self.ideal
        points = (values - self.ideal) / np.where(span > 0, span, 1)
        projections = np.dot(points, unit(self.weights).T)
        squared = np.maximum(0, np.sum(points**2, axis=1, keepdims=True) - projections**2)
        scores = self.scalarize(values[:, None, :], np.arange(self.pop_size))
        return stable_assignment(scores.T, squared)

    def evolve(self, epoch):
        for _ in range(5):
            chosen = self.allocate()
            self.visits[chosen] += 1
            children = [self.propose(i, self.mating_pool(i)) for i in chosen]
            pool = self.pop.agents + children
            values = np.array([a.costs for a in pool])
            self.ideal = np.minimum(self.ideal, values.min(axis=0))
            keep = self.match(values)
            self.pop = Population([pool[i] for i in keep])
            self.costs = values[keep]
            self.update_archive(children)
            self.refresh_utility()

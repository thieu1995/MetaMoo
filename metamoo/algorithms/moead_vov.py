"""MOEA/D with virtual objective vectors (Takagi et al., 2021)."""

from math import comb

import numpy as np

from metamoo.algorithms.moead import MOEAD
from metamoo.core.prototype import Population
from metamoo.utils.pareto import rank_agents
from metamoo.utils.ref_point import generate_reference_points, simplex_design
from metamoo.utils.selection import normalize, unit


def virtual_vectors(points, rays, threshold, block=256):
    """Project the least distant point for each ray without a full distance matrix."""
    points = points[np.linalg.norm(points, axis=1) > 0]
    if len(points) == 0:
        return points
    norms = np.sum(points**2, axis=1)
    result = []
    for start in range(0, len(rays), block):
        directions = unit(rays[start : start + block])
        projection = np.dot(directions, points.T)
        squared = np.maximum(0, norms - projection**2)
        idx = squared.argmin(axis=1)
        rows = np.arange(len(idx))
        keep = squared[rows, idx] < threshold**2
        result.append(directions[keep] * projection[rows, idx][keep, None])
    return np.vstack(result)


def representatives(points, n):
    """Cover the extreme rays and greedily maximize minimum L_0.5 separation."""
    extremes = np.unique(unit(points).argmax(axis=0)).tolist()
    chosen = extremes[:n]
    nearest = np.full(len(points), np.inf)
    for j in chosen:
        nearest = np.minimum(nearest, np.sqrt(np.abs(points - points[j])).sum(axis=1))
    while len(chosen) < min(len(points), n):
        nearest[chosen] = -1
        j = nearest.argmax()
        chosen.append(j)
        nearest = np.minimum(nearest, np.sqrt(np.abs(points - points[j])).sum(axis=1))
    return points[chosen]


class MOEADVOV(MOEAD):
    """Alternate inverse Chebyshev search with virtual vector generation."""

    batch_variation = True

    def __init__(
        self,
        epoch,
        pop_size,
        *,
        period=100,
        updates=9,
        threshold=0.02,
        rays=20000,
        n_neighbors=None,
        **kwargs,
    ):
        if n_neighbors is None:
            n_neighbors = max(2, (pop_size + 9) // 10)
        super().__init__(epoch, pop_size, aggregation="inverse", n_neighbors=n_neighbors, **kwargs)
        if (
            any(not isinstance(k, int) or k < 1 for k in (period, updates, rays))
            or not 0 < threshold < np.inf
        ):
            raise ValueError("Invalid schedule, ray count or threshold")
        self.period, self.updates, self.threshold, self.rays = period, updates, threshold, rays

    def initial_weights(self):
        return simplex_design(self.problem.n_objs, self.pop_size, self.ref_dirs)

    def post_initialization_hook(self):
        super().post_initialization_hook()
        self.external = list(self.archive)
        self.adjustments = 0
        self.grid = None

    def ray_grid(self):
        m = self.problem.n_objs
        h = 1 if m > 2 else max(1, self.rays - 1)
        while comb(h + m - 1, m - 1) < self.rays:
            h += 1
        if comb(h + m - 1, m - 1) > 2 * self.rays:
            return self.generator.dirichlet(np.ones(m), self.rays)
        grid = generate_reference_points(m, h)
        return grid[np.linspace(0, len(grid) - 1, self.rays, dtype=int)]

    def estimate(self, normalized):
        return virtual_vectors(normalized, self.grid, self.threshold)

    def adapt(self):
        values = np.array([p.costs for p in self.external])
        normalized = normalize(values)
        if self.grid is None:
            self.grid = self.ray_grid()
        extra = self.estimate(normalized)
        pool = np.unique(np.vstack((normalized, extra)), axis=0)
        pool = pool[pool.sum(axis=1) > 0]
        if not len(pool):
            return
        w = representatives(pool, self.pop_size) * np.ptp(values, axis=0)
        w = w[w.sum(axis=1) > 0]
        if not len(w):
            return
        w = w / w.sum(axis=1, keepdims=True)
        if len(w) < self.pop_size:
            w = np.vstack((w, self.weights[: self.pop_size - len(w)]))
        self.set_weights(w)
        best = [np.argmin(self.scalarize(values, i)) for i in range(self.pop_size)]
        self.pop = Population([self.external[i].copy() for i in best])
        self.costs = values[best]
        self.adjustments += 1

    def evolve(self, epoch):
        children = []
        for i in range(self.pop_size):
            indices = self.neighbors[i]
            child = self.propose(i, indices)
            self.offer(child, indices)
            children.append(child)
        self.update_archive(children)
        if epoch <= self.period * self.updates:
            pool = self.external + children
            first = rank_agents(pool, limit=1)[0]
            self.external = [pool[j] for j in first[-5000:]]
            if epoch % self.period == 0:
                self.adapt()

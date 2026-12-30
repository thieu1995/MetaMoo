"""Multiobjective evolutionary algorithm based on decomposition (Zhang and Li, 2007)."""

import math

import numpy as np
from scipy.spatial.distance import cdist

from metamoo.algorithms.nsga1 import GeneticOptimizer
from metamoo.utils.ref_point import reference_directions
from metamoo.utils.selection import unit


def aggregate(values, weights, ideal, method="tchebycheff", theta=5.0, nadir=None):
    """Scalarize aligned or broadcastable objective and weight arrays."""
    if method == "weighted_sum":
        return np.sum(values * weights, axis=-1)
    delta = values - ideal
    if method == "pbi":
        directions = unit(weights)
        projection = np.sum(delta * directions, axis=-1, keepdims=True)
        distance = np.linalg.norm(delta - projection * directions, axis=-1)
        return np.abs(projection[..., 0]) + theta * distance
    weights = np.maximum(weights, 1e-6)
    if method == "inverse":
        return np.max(np.abs(delta) / weights, axis=-1)
    if method == "normalized":
        span = nadir - ideal
        delta = delta / np.where(span > 0, span, 1)
    elif method != "tchebycheff":
        raise ValueError("Unknown aggregation")
    return np.max(weights * np.abs(delta), axis=-1)


class MOEAD(GeneticOptimizer):
    """One incumbent per direction with immediate neighborhood replacement."""

    batch_variation = False

    def __init__(
        self,
        epoch,
        pop_size,
        crossover=None,
        mutator=None,
        n_neighbors=None,
        seed=None,
        repairer=None,
        *,
        aggregation="tchebycheff",
        theta=5.0,
        ref_dirs=None,
        **kwargs,
    ):
        super().__init__(epoch, pop_size, crossover, mutator, seed, repairer, **kwargs)
        self.n_neighbors = min(10, pop_size) if n_neighbors is None else n_neighbors
        if not isinstance(self.n_neighbors, int) or not 2 <= self.n_neighbors <= pop_size:
            raise ValueError("n_neighbors must be between 2 and pop_size")
        if aggregation not in ("tchebycheff", "pbi", "normalized", "inverse", "weighted_sum"):
            raise ValueError("Unknown aggregation")
        if theta < 0 or not np.isfinite(theta):
            raise ValueError("theta must be nonnegative and finite")
        self.aggregation, self.theta, self.ref_dirs = aggregation, theta, ref_dirs

    def initial_weights(self):
        m = self.problem.n_objs
        if self.ref_dirs is not None:
            weights = reference_directions(m, None, self.ref_dirs, self.pop_size)
            if len(weights) != self.pop_size:
                raise ValueError("ref_dirs must have pop_size rows")
            return weights
        if m == 2:
            x = np.linspace(0, 1, self.pop_size)
            return np.column_stack([x, 1 - x])
        weights = self.generator.dirichlet(np.ones(m), self.pop_size)
        if self.pop_size >= m:
            weights[:m] = np.eye(m)
        return weights

    def set_weights(self, weights):
        self.weights = weights
        distances = cdist(weights, weights)
        np.fill_diagonal(distances, -1)
        self.neighbors = distances.argsort(axis=1, kind="stable")[:, : self.n_neighbors]
        self._positive_weights = np.maximum(weights, 1e-6)

    def post_initialization_hook(self):
        self.set_weights(self.initial_weights())
        self.costs = self.pop.get_costs()
        self.ideal = self.costs.min(axis=0)
        self.update_archive(self.pop.agents)

    def scalarize(self, values, indices):
        if self.aggregation == "tchebycheff":
            return np.max(self._positive_weights[indices] * np.abs(values - self.ideal), axis=-1)
        nadir = self.costs.max(axis=0) if self.aggregation == "normalized" else None
        return aggregate(values, self.weights[indices], self.ideal, self.aggregation, self.theta, nadir)

    def subproblems(self, epoch):
        return self.generator.permutation(self.pop_size)

    def mating_pool(self, i):
        return self.neighbors[i]

    def propose(self, i, indices):
        parents = [self.pop.agents[j] for j in self.generator.choice(indices, 2, replace=False)]
        return self.offspring(parents)

    def replacements(self, child, indices):
        improve = self.scalarize(child.costs, indices) <= self.scalarize(self.costs[indices], indices)
        return indices[improve]

    def offer(self, child, indices):
        self.ideal = np.minimum(self.ideal, child.costs)
        replaced = self.replacements(child, indices)
        self.costs[replaced] = child.costs
        for j in replaced:
            self.pop.agents[j] = child.copy()
        return replaced

    def evolve(self, epoch):
        children = []
        self.costs = self.pop.get_costs()
        for i in self.subproblems(epoch):
            indices = self.mating_pool(i)
            child = self.propose(i, indices)
            self.offer(child, indices)
            children.append(child)
        self.update_archive(children)


class LimitedMOEAD(MOEAD):
    """Choose a random local or global pool and bound the number of replacements."""

    def __init__(self, epoch, pop_size, *, delta=0.9, max_replacements=None, n_neighbors=None, **kwargs):
        if n_neighbors is None:
            n_neighbors = max(2, math.ceil(pop_size / 10))
        super().__init__(epoch, pop_size, n_neighbors=n_neighbors, **kwargs)
        if not 0 <= delta <= 1:
            raise ValueError("delta must be a probability")
        if max_replacements is None:
            max_replacements = math.ceil(pop_size / 100)
        if not isinstance(max_replacements, int) or not 1 <= max_replacements <= pop_size:
            raise ValueError("Invalid replacement cap")
        self.delta = delta
        self.max_replacements = max_replacements

    def mating_pool(self, i):
        if self.generator.random() < self.delta:
            return self.generator.permutation(self.neighbors[i])
        return self.generator.permutation(self.pop_size)

    def replacements(self, child, indices):
        return super().replacements(child, indices)[: self.max_replacements]

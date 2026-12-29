"""Multiobjective evolutionary algorithm based on decomposition (Zhang and Li, 2007)."""

import numpy as np
from scipy.spatial.distance import cdist

from metamoo.algorithms.nsga1 import GeneticOptimizer


class MOEAD(GeneticOptimizer):
    """Weighted Tchebycheff decomposition with local mating and replacement."""

    # Replacement is immediate, so keep the single-child variation defaults.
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
        **kwargs,
    ):
        super().__init__(epoch, pop_size, crossover, mutator, seed, repairer, **kwargs)
        self.n_neighbors = min(10, pop_size) if n_neighbors is None else n_neighbors
        if not isinstance(self.n_neighbors, int) or not 2 <= self.n_neighbors <= pop_size:
            raise ValueError("n_neighbors must be between 2 and pop_size")

    def post_initialization_hook(self):
        m = self.problem.n_objs
        if m == 2:
            x = np.linspace(0, 1, self.pop_size)
            self.weights = np.column_stack([x, 1 - x])
        else:
            self.weights = self.generator.dirichlet(np.ones(m), self.pop_size)
            if self.pop_size >= m:
                self.weights[:m] = np.eye(m)
        distances = cdist(self.weights, self.weights)
        self.neighbors = np.argsort(distances, axis=1, kind="stable")[:, : self.n_neighbors]
        self._positive_weights = np.maximum(self.weights, 1e-6)
        self.ideal = self.pop.get_costs().min(axis=0)
        self.update_archive(self.pop.agents)

    def scalarize(self, values, indices):
        """Evaluate each candidate against its associated subproblem."""
        return np.max(self._positive_weights[indices] * np.abs(values - self.ideal), axis=-1)

    def evolve(self, epoch):
        children = []
        costs = self.pop.get_costs()
        for i in self.generator.permutation(self.pop_size):
            indices = self.neighbors[i]
            parents = [self.pop.agents[j] for j in self.generator.choice(indices, 2, replace=False)]
            child = self.offspring(parents)
            children.append(child)
            candidate = child.costs
            self.ideal = np.minimum(self.ideal, candidate)
            improve = self.scalarize(candidate, indices) <= self.scalarize(costs[indices], indices)
            replaced = indices[improve]
            costs[replaced] = candidate
            for j in replaced:
                self.pop.agents[j] = child.copy()
        self.update_archive(children)

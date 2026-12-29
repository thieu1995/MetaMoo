"""Strength Pareto Evolutionary Algorithm 2 (Zitzler, Laumanns and Thiele, 2001)."""

import numpy as np
from scipy.spatial.distance import cdist

from metamoo.algorithms.nsga1 import GeneticOptimizer
from metamoo.core.prototype import Population
from metamoo.utils.pareto import dominance_matrix


class SPEA2(GeneticOptimizer):
    """Use the fixed-size survivor population as the SPEA2 mating archive."""

    @staticmethod
    def fitness(values):
        """Sum the strength of dominators and add k-nearest-neighbor density."""
        dominance = dominance_matrix(values)
        raw = dominance.T @ dominance.sum(axis=1)
        distances = cdist(values, values)
        np.fill_diagonal(distances, np.inf)
        k = max(1, int(np.sqrt(len(values))))
        density = 1 / (2 + np.partition(distances, k - 1, axis=1)[:, k - 1])
        return raw + density, distances

    @staticmethod
    def survivors(fitness, distances, size):
        keep = np.flatnonzero(fitness < 1).tolist()
        if len(keep) <= size:
            return np.argsort(fitness, kind="stable")[:size]
        while len(keep) > size:
            # Break nearest-neighbor ties with the second, third, ... distances.
            ordered = np.sort(distances[np.ix_(keep, keep)], axis=1)
            remove = min(range(len(keep)), key=lambda i: tuple(ordered[i]))
            keep.pop(remove)
        return keep

    def post_initialization_hook(self):
        self.scores, _ = self.fitness(self.pop.get_objectives())

    def tournament(self):
        a, b = self.generator.choice(self.pop_size, 2, replace=False)
        return self.pop.agents[a if self.scores[a] <= self.scores[b] else b]

    def evolve(self, epoch):
        children = [self.offspring([self.tournament(), self.tournament()]) for _ in range(self.pop_size)]
        pool = Population(self.pop.agents + children)
        scores, distances = self.fitness(pool.get_objectives())
        keep = self.survivors(scores, distances, self.pop_size)
        self.pop = Population([pool.agents[i] for i in keep])
        self.scores = scores[keep]

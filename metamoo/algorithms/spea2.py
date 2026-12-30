"""Strength Pareto Evolutionary Algorithm 2 (Zitzler, Laumanns and Thiele, 2001)."""

import numpy as np
from scipy.spatial.distance import cdist

from metamoo.algorithms.nsga1 import GeneticOptimizer
from metamoo.core.prototype import Population
from metamoo.utils.pareto import dominance_matrix


class SPEA2(GeneticOptimizer):
    """Use the fixed-size survivor population as the SPEA2 mating archive."""

    def __init__(self, *args, archive_size=None, **kwargs):
        super().__init__(*args, **kwargs)
        if archive_size is not None and (not isinstance(archive_size, (int, np.integer)) or archive_size < 2):
            raise ValueError("archive_size must be an integer >= 2")
        self.archive_size = self.pop_size if archive_size is None else archive_size

    @staticmethod
    def distances(values):
        return cdist(values, values)

    @classmethod
    def fitness(cls, values, cv=None):
        """Sum the strength of dominators and add k-nearest-neighbor density."""
        dominance = dominance_matrix(values)
        if cv is not None:
            cv = np.asarray(cv)
            dominance = np.where(cv[:, None] == cv, dominance, cv[:, None] < cv)
        raw = dominance.T @ dominance.sum(axis=1)
        distances = cls.distances(values)
        np.fill_diagonal(distances, np.inf)
        k = max(1, int(np.sqrt(len(values))))
        density = 1 / (2 + np.partition(distances, k - 1, axis=1)[:, k - 1])
        return raw + density, distances

    @staticmethod
    def survivors(fitness, distances, size):
        keep = np.flatnonzero(fitness < 1).tolist()
        if len(keep) <= size:
            return np.argsort(fitness, kind="stable")[:size]
        active = np.array(keep)
        remaining = distances[np.ix_(active, active)]
        alive = np.ones(len(active), dtype=bool)
        for _ in range(len(active) - size):
            # Only endpoints of a globally shortest edge can lose the lexicographic tie.
            nearest = remaining.min(axis=1)
            tied = np.flatnonzero(alive & (nearest == nearest.min()))
            ordered = np.sort(remaining[tied], axis=1)
            if len(tied) == 2:
                diff = np.flatnonzero(ordered[0] != ordered[1])
                pos = int(bool(len(diff)) and ordered[1, diff[0]] < ordered[0, diff[0]])
            else:
                pos = np.lexsort(ordered.T[::-1])[0]
            discard = tied[pos]
            alive[discard] = False
            remaining[discard, :] = remaining[:, discard] = np.inf
        return active[alive].tolist()

    def select_archive(self, pool):
        """Retain fitness values from the union for the next mating tournament."""
        scores, distances = self.fitness(pool.get_costs())
        if len(scores) <= self.archive_size:
            self.pop, self.scores = pool, scores
        else:
            keep = self.survivors(scores, distances, self.archive_size)
            self.pop = Population([pool.agents[i] for i in keep])
            self.scores = scores[keep]

    def post_initialization_hook(self):
        self.select_archive(self.pop)

    def tournament(self):
        a, b = self.generator.integers(len(self.scores), size=2)
        return self.pop.agents[a if self.scores[a] <= self.scores[b] else b]

    def evolve(self, epoch):
        a, b = self.generator.integers(len(self.scores), size=(2, 2 * self.pop_size))
        winners = np.where(self.scores[a] <= self.scores[b], a, b).reshape(2, self.pop_size)
        children = self.children(*winners)
        self.select_archive(Population(self.pop.agents + children))

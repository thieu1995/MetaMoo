"""Multiobjective evolutionary algorithm in polar coordinates (Denysiuk et al.)."""

import numpy as np
from scipy.spatial.distance import cdist

from metamoo.algorithms.nsga1 import GeneticOptimizer
from metamoo.core.prototype import Agent


def cell(x, bins, n):
    angles = np.arctan2(x[1:], np.sqrt(np.cumsum(x[:-1] ** 2)))
    digits = np.maximum(np.ceil(angles * 2 * bins / np.pi).astype(int) - 1, 0)
    index = 0
    for v in digits:
        index = index * bins + int(v)
    return index * n // bins ** len(digits)


def grid(n, m):
    bins = int(np.ceil(n ** (1 / (m - 1)) - 1e-12))
    total = bins ** (m - 1)
    codes = [(j * total + n - 1) // n for j in range(n)]
    coords = np.array([[(i // bins**k) % bins for k in range(m - 1)] for i in codes])
    return bins, coords


class MOEAPC(GeneticOptimizer):
    """One slot per polar region with dynamic ideal-point relocation."""

    min_population = 3

    def __init__(self, epoch, pop_size, *, delta=0.8, neighbors=20, scale=0.5, **kwargs):
        super().__init__(epoch, pop_size, **kwargs)
        if not isinstance(neighbors, int) or neighbors < 3 or not 0 <= delta <= 1 or not 0 < scale <= 2:
            raise ValueError("Need neighbors >= 3, delta in [0,1] and scale in (0,2]")
        self.delta, self.neighbors, self.scale = delta, neighbors, scale

    def post_initialization_hook(self):
        self.bins, coords = grid(self.pop_size, self.problem.n_objs)
        self.local = cdist(coords, coords).argsort(axis=1)[:, : self.neighbors]
        self.ideal = self.pop.get_costs().min(0)

    def offer(self, child):
        self.ideal = np.minimum(self.ideal, child.costs)
        for _ in range(self.pop_size + 1):
            x = child.costs - self.ideal
            i = cell(x, self.bins, self.pop_size)
            incumbent = self.pop.agents[i]
            y = incumbent.costs - self.ideal
            occupied = cell(y, self.bins, self.pop_size) == i
            better = np.linalg.norm(x) < np.linalg.norm(y) if occupied else np.any(x < y)
            if child.cv > incumbent.cv or (child.cv == incumbent.cv and not better):
                return
            self.pop.agents[i] = child
            if occupied:
                return
            child = incumbent

    def evolve(self, epoch):
        for _ in range(self.pop_size):
            source = (
                self.local[self.generator.integers(self.pop_size)]
                if self.generator.random() < self.delta
                else self.pop_size
            )
            a, b, c = [self.pop.agents[i].solution for i in self.generator.choice(source, 3, replace=False)]
            trial = self.mutator.do(Agent(a + self.scale * (b - c)))
            self.offer(self.make_agent(trial.solution))

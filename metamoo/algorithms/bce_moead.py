"""Bi-criterion evolution with limited MOEA/D replacement."""

import math

import numpy as np

from metamoo.algorithms.bce_ibea import ParetoExploration
from metamoo.algorithms.moead import MOEAD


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


class BCEMOEAD(ParetoExploration, LimitedMOEAD):
    """Cooperate through an independent Pareto population and decomposition incumbents."""

    def __init__(self, *args, aggregation="inverse", **kwargs):
        super().__init__(*args, aggregation=aggregation, **kwargs)

    def post_initialization_hook(self):
        super().post_initialization_hook()
        self.maintain(self.pop.agents)

    def insert_explorer(self, child):
        self.ideal = np.minimum(self.ideal, child.costs)
        indices = self.generator.permutation(self.pop_size)
        chosen = self.replacements(child, indices)[:1]
        for j in chosen:
            self.pop.agents[j] = child.copy()
            self.costs[j] = child.costs

    def evolve(self, epoch):
        children = self.explore()
        for child in children:
            self.insert_explorer(child)
        for i in range(self.pop_size):
            indices = self.mating_pool(i)
            child = self.propose(i, indices)
            self.offer(child, indices)
            children.append(child)
        self.maintain(self.archive + children)

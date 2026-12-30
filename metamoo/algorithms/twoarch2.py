"""Two-archive many-objective optimization."""

import numpy as np

from metamoo.algorithms.ibea import additive_epsilon, indicator_survivors
from metamoo.algorithms.nsga1 import GeneticOptimizer
from metamoo.core.prototype import Population


class TwoArch2(GeneticOptimizer):
    def __init__(self, *args, capacity=None, p=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.capacity = self.pop_size if capacity is None else capacity
        if not isinstance(self.capacity, int) or self.capacity < 1 or (p is not None and not 0 < p <= 1):
            raise ValueError("Use positive capacity and 0 < p <= 1")
        self.p = p

    def convergence(self, pool):
        if len(pool) <= self.capacity:
            return list(pool)
        indicator = additive_epsilon(Population(pool).get_costs())
        scale = np.max(np.abs(indicator), axis=0)
        loss = -indicator / np.where(scale > 0, scale, 1) / 0.05
        np.fill_diagonal(loss, -np.inf)
        return [pool[i] for i in indicator_survivors(loss, self.capacity)]

    def diversity(self, pool):
        front = self.find_extreme_points(pool)
        if len(front) <= self.pop_size:
            return front
        x = Population(front).get_costs()
        p = self.p or 1 / x.shape[1]
        extremes = np.unique(np.r_[x.argmin(axis=0), x.argmax(axis=0)])
        if len(extremes) > self.pop_size:
            extremes = self.generator.choice(extremes, self.pop_size, replace=False)
        chosen = list(extremes)
        nearest = np.full(len(x), np.inf)
        for i in chosen:
            nearest = np.minimum(nearest, (np.abs(x - x[i]) ** p).sum(axis=1))
        nearest[chosen] = -np.inf
        while len(chosen) < self.pop_size:
            i = nearest.argmax()
            chosen.append(i)
            nearest = np.minimum(nearest, (np.abs(x - x[i]) ** p).sum(axis=1))
            nearest[i] = -np.inf
        return [front[j] for j in chosen]

    def post_initialization_hook(self):
        self.ca = self.convergence(self.pop.agents)
        self.pop = Population(self.diversity(self.pop.agents))

    def evolve(self, epoch):
        rng = self.generator
        trials = []
        for _ in range(self.pop_size):
            i, j = rng.integers(len(self.ca), size=2)
            a = self.ca[i] if self.dominates(self.ca[i], self.ca[j]) else self.ca[j]
            b = self.pop.agents[rng.integers(len(self.pop.agents))]
            trials.append(self.crossover.do([a, b]).solution)
        for i in rng.integers(len(self.ca), size=self.pop_size):
            trials.append(self.mutator.do(self.ca[i].copy()).solution)
        offspring = self.make_agents(trials)
        self.ca = self.convergence(self.ca + offspring)
        self.pop = Population(self.diversity(self.pop.agents + offspring))

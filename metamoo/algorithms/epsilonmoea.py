"""Steady-state epsilon-dominance MOEA."""

import numpy as np

from metamoo.algorithms.nsga1 import GeneticOptimizer
from metamoo.core.prototype import Population


class EpsilonMOEA(GeneticOptimizer):
    def __init__(self, *args, epsilon=0.06, **kwargs):
        super().__init__(*args, **kwargs)
        self.epsilon = np.asarray(epsilon, float)
        if not np.isfinite(self.epsilon).all() or np.any(self.epsilon <= 0):
            raise ValueError("epsilon must be finite and positive")

    def post_initialization_hook(self):
        self.origin = self.pop.get_costs().min(axis=0)
        self.width = np.broadcast_to(self.epsilon, self.origin.shape)
        self.archive = []
        for a in self.pop.agents:
            self.offer(a)

    def offer(self, a):
        if not self.archive or a.cv < self.archive[0].cv:
            self.archive = [a]
            return
        if a.cv > self.archive[0].cv:
            return
        f = Population(self.archive).get_costs()
        boxes = np.floor((f - self.origin) / self.width)
        box = np.floor((a.costs - self.origin) / self.width)
        tied = np.flatnonzero(np.all(boxes == box, axis=1))
        if len(tied):
            i = tied[0]
            corner = self.origin + self.width * box
            if np.linalg.norm(a.costs - corner) < np.linalg.norm(f[i] - corner):
                self.archive[i] = a
            return
        if np.any(np.all(boxes <= box, axis=1)):
            return
        discard = np.all(box <= boxes, axis=1)
        self.archive = [old for old, remove in zip(self.archive, discard) if not remove] + [a]

    def evolve(self, epoch):
        pop = self.pop.agents
        for _ in range(self.pop_size):
            a, b = self.generator.choice(self.pop_size, 2, replace=False)
            parent = pop[b] if self.dominates(pop[b], pop[a]) else pop[a]
            child = self.offspring([parent, self.archive[self.generator.integers(len(self.archive))]])
            self.offer(child)
            if any(self.dominates(p, child) for p in pop):
                continue
            inferior = [i for i, p in enumerate(pop) if self.dominates(child, p)]
            i = self.generator.choice(inferior) if inferior else self.generator.integers(self.pop_size)
            pop[i] = child

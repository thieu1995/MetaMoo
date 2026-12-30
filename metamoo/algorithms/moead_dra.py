"""Dynamic resource allocation (Zhang, Liu and Li, 2009)."""

import math

import numpy as np

from metamoo.algorithms.moead_de import MOEADDE


def updated_utility(utility, previous, current):
    delta = (previous - current) / np.maximum(np.abs(previous), np.finfo(float).eps)
    return np.where(delta >= 0.001, 1.0, utility * np.clip(0.95 + 50 * delta, 0.0, 1.0))


class MOEADDRA(MOEADDE):
    """Reserve extremes and prioritize productive subproblems."""

    def __init__(self, epoch, pop_size, *, utility_period=50, **kwargs):
        kwargs.setdefault("max_replacements", math.ceil(pop_size / 100))
        super().__init__(epoch, pop_size, **kwargs)
        if not isinstance(utility_period, int) or utility_period < 1:
            raise ValueError("utility_period must be a positive integer")
        self.utility_period = utility_period

    def post_initialization_hook(self):
        super().post_initialization_hook()
        self.utility = np.ones(self.pop_size)
        self.visits = np.zeros(self.pop_size, int)
        self.tick = 0
        self.previous = self.scalarize(self.costs, np.arange(self.pop_size))

    def allocate(self):
        extremes = np.unique(self.weights.argmax(axis=0))
        selected = extremes.tolist()
        available = np.setdiff1d(np.arange(self.pop_size), extremes)
        while len(selected) < self.pop_size // 5:
            pool = self.generator.choice(len(available), min(10, len(available)), replace=False)
            best = pool[self.utility[available[pool]].argmax()]
            selected.append(available[best])
            available = np.delete(available, best)
        return self.generator.permutation(selected)

    def subproblems(self, epoch):
        for _ in range(5):
            chosen = self.allocate()
            self.visits[chosen] += 1
            yield from chosen
            self.refresh_utility()

    def refresh_utility(self):
        self.tick += 1
        if self.tick % self.utility_period == 0:
            current = self.scalarize(self.costs, np.arange(self.pop_size))
            self.utility = updated_utility(self.utility, self.previous, current)
            self.previous = current

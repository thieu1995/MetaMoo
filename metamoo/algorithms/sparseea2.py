"""Ordered variable grouping for improved SparseEA."""

import numpy as np

from metamoo.algorithms.sparseea import SparseEA


def ordered_groups(x, k):
    k = min(k, x.shape[1])
    ranks = np.argsort(np.argsort(x, axis=1, kind="stable"), axis=1)
    return np.minimum(ranks // (x.shape[1] // k), k - 1)


def group_mutation(x, lb, ub, mask, u):
    span = ub - lb
    pos = (x - lb) / np.where(span > 0, span, 1)
    tail = 2 * np.minimum(u, 1 - u)
    room = np.where(u < 0.5, 1 - pos, pos)
    amount = 1 - (tail + (1 - tail) * room**21) ** (1 / 21)
    return np.clip(x + mask * span * np.where(u < 0.5, -amount, amount), lb, ub)


class SparseEA2(SparseEA):
    def __init__(self, *args, groups=4, **kwargs):
        super().__init__(*args, **kwargs)
        if not isinstance(groups, int) or groups < 1:
            raise ValueError("groups must be a positive integer")
        self.groups = groups

    def vary(self, a, b):
        if self.binary.all():
            return np.ones_like(a), np.zeros_like(a, bool)
        x = self.crossover.batch(a, b)
        groups = ordered_groups(x, self.groups)
        chosen = self.generator.integers(min(x.shape[1], self.groups), size=(len(x), 1))
        mask = groups == chosen
        u = self.generator.random((len(x), 1))
        y = group_mutation(x, self.problem.lb, self.problem.ub, mask, u)
        y[:, self.binary] = 1
        return y, mask

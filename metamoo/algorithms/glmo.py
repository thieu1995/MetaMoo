"""Grouped and linked mutation following Zille's thesis."""

import numpy as np

from metamoo.algorithms._reduced import AlternatingSearch
from metamoo.core.mutator import PolynomialMutator


class LinkedMutation(PolynomialMutator):
    def __init__(self, lb, ub, groups, grouping, rng):
        super().__init__(lb, ub)
        self.groups = min(groups, len(lb))
        self.grouping = grouping
        self.generator = rng

    def batch(self, solutions):
        x = np.clip(np.asarray(solutions, float), self.lb, self.ub)
        if not len(x):
            return x
        n, d = x.shape
        position = np.broadcast_to(np.arange(d), x.shape)
        if self.grouping == "ordered":
            position = x.argsort(axis=1, kind="stable").argsort(axis=1)
        elif self.grouping == "random":
            position = self.generator.random(x.shape).argsort(axis=1)
        active = position * self.groups // d == self.generator.integers(self.groups, size=(n, 1))
        u = self.generator.random((n, 1))
        width = self.ub - self.lb
        gap = np.where(u < 0.5, x - self.lb, self.ub - x) / np.where(width > 0, width, 1)
        power = self.eta + 1
        residue = (1 - gap) ** power
        delta = 1 - (residue + 2 * np.minimum(u, 1 - u) * (1 - residue)) ** (1 / power)
        return np.clip(x + active * width * np.where(u < 0.5, -delta, delta), self.lb, self.ub)


class GLMO(AlternatingSearch):
    def __init__(self, *args, groups=5, grouping="consecutive", **kwargs):
        super().__init__(*args, **kwargs)
        if not isinstance(groups, int) or groups < 1 or grouping not in ("ordered", "consecutive", "random"):
            raise ValueError("Choose positive groups and ordered, consecutive or random grouping")
        self.groups, self.grouping = groups, grouping

    def post_initialization_hook(self):
        super().post_initialization_hook()
        self.outer.mutator = LinkedMutation(
            self.problem.lb, self.problem.ub, self.groups, self.grouping, self.generator
        )

    def evolve(self, epoch):
        self.normal(epoch)

"""Sparse sampling, simulated binary crossover and polynomial mutation."""

import numpy as np

from metamoo.algorithms.nsga2 import NSGA2
from metamoo.core.mutator import PolynomialMutator
from metamoo.core.prototype import Population
from metamoo.core.repairer import BoundRepair
from metamoo.core.space import FloatVar


def stripes(n, d, interval):
    widths = np.rint((1 - np.linspace(*interval, n)) * d).astype(int)
    offset = np.cumsum(widths) - widths
    return (np.arange(d) - offset[:, None]) % d < widths[:, None]


class SNSGA2(NSGA2):
    def __init__(
        self,
        epoch,
        pop_size,
        *,
        sparsity=(0.75, 1.0),
        seed=None,
        repairer=None,
        verbose=False,
        save_history=False,
    ):
        super().__init__(
            epoch, pop_size, seed=seed, repairer=repairer, verbose=verbose, save_history=save_history
        )
        if len(sparsity) != 2 or not 0 <= sparsity[0] <= sparsity[1] <= 1:
            raise ValueError("Expected ordered sparsity limits in [0, 1]")
        self.sparsity = sparsity

    def initialization(self):
        lb, ub = self.problem.lb, self.problem.ub
        if not all(type(b) is FloatVar for b in self.problem.bounds) or np.any((lb > 0) | (ub < 0)):
            raise ValueError("Sparse operators require real intervals containing zero")
        if self._default_repair:
            self.repairer = BoundRepair(lb, ub)
        support = stripes(self.pop_size, len(lb), self.sparsity)
        x = self.generator.uniform(lb, ub, support.shape)
        self.pop = Population(self.make_agents(x * support))
        self.sparse_mutation = PolynomialMutator(0.0, 1.0, mutation_rate=1 / len(lb))
        self.sparse_mutation.generator = self.generator

    def sparse_cross(self, a, b):
        rng = self.generator
        u = rng.random(a.shape)
        beta = np.where(u < 0.5, 2 * u, 1 / (2 * (1 - u))) ** (1 / 21)
        spread = np.where(rng.random(a.shape) < 0.5, 1.0, beta * rng.choice([-1.0, 1.0], a.shape))
        mismatch = (a == 0) != (b == 0)
        count = mismatch.sum()
        spread[mismatch] = rng.permutation(
            np.where(np.arange(count) < round(count * rng.random()), 1.0, -1.0)
        )
        delta = spread * (a - b) / 2
        y = np.vstack(((a + b) / 2 + delta, (a + b) / 2 - delta))
        return np.clip(y, self.problem.lb, self.problem.ub)

    def sparse_mutate(self, x):
        y = np.where(x == 0, 0, self.mutator.batch(x))
        zeros = (y == 0).mean(axis=1, keepdims=True)
        changes = np.rint((zeros - self.sparse_mutation.batch(zeros)) * y.shape[1]).astype(int).ravel()
        for i in np.flatnonzero(changes):
            add = changes[i] > 0
            available = np.flatnonzero((y[i] == 0) == add)
            idx = self.generator.choice(available, abs(changes[i]), replace=False)
            y[i, idx] = self.generator.uniform(self.problem.lb[idx], self.problem.ub[idx]) if add else 0
        return y

    def children(self, first, second):
        x = self.pop.get_solutions()
        k = (len(x) + 1) // 2
        trials = self.sparse_cross(x[first[:k]], x[second[:k]])[: len(x)]
        return self.make_agents(self.sparse_mutate(trials))

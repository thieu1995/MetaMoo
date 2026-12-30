"""Decomposition with differential variation (Li and Zhang, 2009)."""

import numpy as np

from metamoo.algorithms.moead import LimitedMOEAD
from metamoo.core.prototype import Agent


class MOEADDE(LimitedMOEAD):
    """Target-based DE, polynomial perturbation and randomized boundary repair."""

    def __init__(
        self,
        epoch,
        pop_size,
        *,
        scale=0.5,
        cr=1.0,
        eta=20,
        mutation_rate=None,
        max_replacements=2,
        mutator=None,
        **kwargs,
    ):
        super().__init__(epoch, pop_size, max_replacements=max_replacements, mutator=mutator, **kwargs)
        if not (0 < scale <= 2 and 0 <= cr <= 1 and np.isfinite(eta) and eta > 0):
            raise ValueError("Invalid DE scale, crossover probability or mutation exponent")
        if mutation_rate is not None and not 0 <= mutation_rate <= 1:
            raise ValueError("mutation_rate must be a probability")
        self.scale, self.cr, self.eta, self.mutation_rate = scale, cr, eta, mutation_rate
        self.custom_mutation = mutator is not None

    def differential(self, base, a, b):
        mask = self.generator.random(len(base)) < self.cr
        return np.where(mask, base + self.scale * (a - b), base)

    def perturb(self, x):
        if self.custom_mutation:
            x = self.mutator.do(Agent(x)).solution
        else:
            rate = 1 / len(x) if self.mutation_rate is None else self.mutation_rate
            mask = self.generator.random(len(x)) < rate
            u = self.generator.uniform(-1, 1, mask.sum())
            delta = np.sign(u) * (1 - (1 - np.abs(u)) ** (1 / (self.eta + 1)))
            x[mask] += delta * (self.problem.ub[mask] - self.problem.lb[mask])
        if self._default_repair:
            lo, hi = self.problem.lb, self.problem.ub
            invalid = (x < lo) | (x > hi)
            x[invalid] = self.generator.uniform(lo[invalid], hi[invalid])
        return x

    def propose(self, i, indices):
        x = self.pop.agents[i].solution
        a, b = [self.pop.agents[j].solution for j in indices[:2]]
        return self.make_agent(self.perturb(self.differential(x, a, b)))

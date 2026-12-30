"""Inverse Gaussian process models for multiobjective search (Cheng et al.)."""

import numpy as np

from metamoo.algorithms.cpsmoea import ordered
from metamoo.algorithms.nsga1 import GeneticOptimizer
from metamoo.core.prototype import Population
from metamoo.utils.ref_point import simplex_design
from metamoo.utils.selection import angles


def posterior(x, y, query, noise=0.01):
    """Zero-mean GP with kernel k(a,b)=a*b and independent output columns."""
    precision = x @ x + noise**2
    mean = np.outer(query, x @ y / precision)
    return mean, noise * np.sqrt(1 + query**2 / precision)


class IMMOEA(GeneticOptimizer):
    """Inverse modeling within angular partitions of the objective space."""

    def __init__(self, epoch, pop_size, *, groups=10, variables=3, **kwargs):
        super().__init__(epoch, pop_size, **kwargs)
        if not all(isinstance(v, int) and v > 0 for v in (groups, variables)):
            raise ValueError("groups and variables must be positive")
        self.groups, self.variables = min(groups, pop_size), variables

    def post_initialization_hook(self):
        self.w = simplex_design(self.problem.n_objs, self.groups)
        self.capacity = np.array(list(map(len, np.array_split(np.arange(self.pop_size), self.groups))))

    def inverse(self, x, f):
        rng = self.generator
        n, m = f.shape
        if n < 2 * m:
            return x.copy()
        batches = []
        for col in f.T:
            ids = rng.choice(n, n // m, replace=False)
            dims = rng.choice(x.shape[1], min(x.shape[1], self.variables), replace=False)
            y = x[ids]
            lo, hi = col.min(), col.max()
            query = np.linspace(lo - 0.5 * (hi - lo), hi + 0.5 * (hi - lo), len(ids))
            mean, std = posterior(col[ids], y[:, dims], query)
            y[:, dims] = mean + std[:, None] * rng.random(len(dims)) * rng.normal(size=mean.shape)
            batches.append(y)
        return np.vstack(batches)

    def generate(self, labels):
        x, f = self.pop.get_solutions(), self.pop.get_costs()
        trial = np.vstack([self.inverse(x[labels == j], f[labels == j]) for j in np.unique(labels)])
        lb, ub = self.problem.lb, self.problem.ub
        invalid = (trial < lb) | (trial > ub)
        trial[invalid] = self.generator.uniform(lb, ub, trial.shape)[invalid]
        return self.make_agents(self.mutator.batch(trial))

    def evolve(self, epoch):
        labels = angles(self.pop.get_costs(), self.w).argmin(1)
        pool = self.pop.agents + self.generate(labels)
        labels = angles(Population(pool).get_costs(), self.w).argmin(1)
        keep = []
        for j in np.unique(labels):
            keep.extend(ordered([pool[i] for i in np.flatnonzero(labels == j)])[: self.capacity[j]])
        self.pop = Population(keep)

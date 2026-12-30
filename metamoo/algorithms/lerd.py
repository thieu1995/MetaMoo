"""Reformulated decision variable analysis (He et al.)."""

import numpy as np

from metamoo.algorithms._cooperation import tournaments
from metamoo.algorithms._ranked import scores_from_fronts
from metamoo.algorithms.cpsmoea import ordered
from metamoo.algorithms.moead_de import MOEADDE
from metamoo.core.mutator import PolynomialMutator
from metamoo.core.prototype import Population
from metamoo.utils.pareto import front_indices
from metamoo.utils.ref_point import simplex_design
from metamoo.utils.selection import normalize


def order(f):
    rank, crowd = scores_from_fronts(f, front_indices(f))
    return np.lexsort((-crowd, rank))


class LERD(MOEADDE):
    """Find useful variable subsets, optimize both halves and refine by decomposition."""

    def __init__(self, epoch, pop_size, *, samples=3, partitions=10, inner=20, warmup=20, **kwargs):
        super().__init__(epoch, pop_size, aggregation="inverse", max_replacements=pop_size, **kwargs)
        if not all(isinstance(v, int) and v >= 1 for v in (samples, partitions, inner, warmup)):
            raise ValueError("Use positive integer search counts")
        self.samples, self.partitions, self.inner, self.warmup = samples, partitions, inner, warmup

    def decompose(self, sweeps):
        n = self.pop_size
        f = self.pop.get_costs()
        self.ideal = f.min(0)
        self.set_weights(np.maximum(self.base * np.ptp(f, axis=0), 1e-6))
        costs = self.scalarize(f[:, None, :], np.arange(n))
        assignment = np.empty(n, int)
        for j, row in enumerate(costs):
            i = row.argmin()
            assignment[i] = j
            costs[:, i] = np.inf
        self.pop = Population([self.pop.agents[i] for i in assignment])
        self.costs = f[assignment].copy()
        for _ in range(sweeps):
            for i in range(n):
                ids = self.mating_pool(i)
                self.offer(self.propose(i, ids), ids)

    def post_initialization_hook(self):
        self.base = simplex_design(self.problem.n_objs, self.pop_size)
        self.decompose(self.warmup)
        self.masks = self.generator.random((self.partitions, self.problem.n_dims)) < 0.5

    def assess(self, masks):
        x, f = self.pop.get_solutions(), self.pop.get_costs()
        base = x[normalize(f).sum(1).argmin()]
        active = np.repeat(masks, self.samples, axis=0)
        y = self.problem.lb + 0.25 * self.generator.random(active.shape) * np.ptp(x, axis=0)
        trials = Population(self.make_agents(np.where(active, y, base)))
        score = ((trials.get_costs() - f.min(0)) / (np.ptp(f, axis=0) + 1e-6)).sum(1)
        return trials.agents, np.column_stack((score.reshape(len(masks), -1).min(1), masks.sum(1)))

    def search_group(self, group):
        if not group.any():
            return
        n, rng = self.pop_size, self.generator
        x = self.pop.get_solutions()
        a, b = rng.integers(n, size=(2, n))
        y = x[tournaments(rng, normalize(self.pop.get_costs()).sum(1), n)]
        mutant = x + 0.5 * (x[a] - x[b])
        rate = min(1, self.problem.n_objs / (2 * group.sum()))
        op = PolynomialMutator(
            self.problem.lb[group], self.problem.ub[group], mutation_rate=rate, seed=int(rng.integers(2**32))
        )
        y[:, group] = op.batch(mutant[:, group])
        self.pop = Population(ordered(self.pop.agents + self.make_agents(y))[:n])

    def evolve(self, epoch):
        start = self.nfe_counter
        rng = self.generator
        pool, fit = self.assess(self.masks)
        for _ in range(self.inner):
            n, d = self.masks.shape
            i, j = tournaments(rng, order(fit).argsort(), 2 * n).reshape(2, n)
            swap = np.arange(d) >= rng.integers(1, d + 1, size=(n, 1))
            a, b = self.masks[i], self.masks[j]
            children = np.vstack((np.where(swap, a, b), np.where(swap, b, a)))
            children ^= rng.random(children.shape) < 1 / d
            extra, scores = self.assess(children)
            pool += extra
            fit = np.vstack((fit, scores))
            keep = order(fit)[:n]
            self.masks, fit = np.vstack((self.masks, children))[keep], fit[keep]
        self.pop = Population(ordered(self.pop.agents + pool)[: self.pop_size])
        for mask in self.masks:
            self.search_group(mask)
            self.search_group(~mask)
        self.decompose(int(np.ceil((self.nfe_counter - start) / self.pop_size)))

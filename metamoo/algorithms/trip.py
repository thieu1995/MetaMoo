"""Combine push–pull decomposition with two cooperating genetic populations."""

import numpy as np

from metamoo.algorithms._cooperation import tournaments
from metamoo.algorithms.pps import PPS
from metamoo.algorithms.spea2 import SPEA2
from metamoo.core.crossover import SBXCrossover
from metamoo.core.mutator import PolynomialMutator
from metamoo.core.prototype import Population
from metamoo.utils.ref_point import simplex_design
from metamoo.utils.selection import angles, unit


def regional_order(pool, w, alpha, power=None):
    f, cv = Population(pool).get_costs(), Population(pool).get_cv()
    z = f.min(0)
    labels = angles(f - z, w).argmin(1)
    transformed = f.copy()
    bad = cv > 0
    if power is None:
        ray = unit(w)[angles(f.max(0, keepdims=True) - z, w).argmin()]
        transformed[bad] = f.max(0) + cv[bad, None] * ray
    elif bad.any():
        for i in np.unique(labels):
            group = labels == i
            mask = group & bad
            transformed[mask] += (cv[mask, None] / cv.max()) ** power * (f[group].max(0) - f[mask])
    fit, d = SPEA2.fitness(f, cv) if power is None else SPEA2.fitness(transformed)
    # Use the original geometry for density and truncation.
    if power is not None:
        d = SPEA2.distances(f)
        np.fill_diagonal(d, np.inf)
    k = max(0, int(len(pool) ** 0.5) - 1)
    crowd = np.partition(d, k, axis=1)[:, k]
    removed = np.ones(len(pool), bool)
    removed[SPEA2.survivors(fit, d, len(w))] = False
    convergence = np.lexsort((-crowd, removed, np.floor(fit))).argsort()
    depth = np.empty(len(pool), int)
    for i in np.unique(labels):
        row = np.flatnonzero(labels == i)
        depth[row] = ((transformed[row] - z) @ w[i]).argsort().argsort()
    diversity = np.lexsort((-crowd, depth)).argsort()
    return (alpha * convergence + (1 - alpha) * diversity).argsort(kind="stable")[: len(w)]


class TriP(PPS):
    """One decomposition task plus a strict and a relaxed regional task."""

    def __init__(self, epoch, pop_size, *, threshold=0.1, tau=0.05, **kwargs):
        super().__init__(epoch, pop_size, threshold=threshold, tau=tau, **kwargs)

    @property
    def initial_size(self):
        return 3 * self.pop_size

    def initial_weights(self):
        return simplex_design(self.problem.n_objs, self.pop_size)

    def post_initialization_hook(self):
        n = self.pop_size
        self.strict = self.pop.agents[n : 2 * n]
        self.relaxed = self.pop.agents[2 * n :]
        self.pop = Population(self.pop.agents[:n])
        super().post_initialization_hook()
        args = self.problem.lb, self.problem.ub
        self.sbx = SBXCrossover(*args, seed=int(self.generator.integers(2**32)))
        self.polynomial = PolynomialMutator(*args, seed=int(self.generator.integers(2**32)))

    def evolve(self, epoch):
        super().evolve(epoch)
        n = self.pop_size
        keys = {tuple(a.costs) for a in self.strict}
        difference = sum(tuple(a.costs) not in keys for a in self.relaxed) / n
        power = np.exp(np.clip(self.epoch - 2 * epoch, -40, 40)) / max(difference, 1e-6)
        alpha = np.tanh(2.5 * epoch / self.epoch)

        def choose(pool, exponent):
            return [pool[i] for i in regional_order(pool, self.weights, alpha, exponent)]

        parents = choose(self.strict, None) + choose(self.relaxed, power)
        x = Population(parents).get_solutions()
        a, b = tournaments(self.generator, np.tile(np.arange(n), 2), 2 * n).reshape(2, n)
        new = self.make_agents(self.polynomial.batch(self.sbx.batch(x[a], x[b])))
        self.strict = choose(self.strict + new, None)
        self.relaxed = choose(self.relaxed + new, power)
        if epoch == self.epoch:
            self.update_archive(self.strict)

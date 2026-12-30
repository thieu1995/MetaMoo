"""Use a constraint-aware ratio indicator and a second mating archive."""

import numpy as np

from metamoo.algorithms.imtcmo import neighbors
from metamoo.algorithms.nsga1 import GeneticOptimizer
from metamoo.algorithms.prea import region
from metamoo.core.mutator import PolynomialMutator
from metamoo.core.prototype import Population
from metamoo.utils.ref_point import simplex_design
from metamoo.utils.selection import angles


def indicator(x, cv):
    logs = np.log(x)
    delta = logs[None, :, :] - logs[:, None, :]
    hi, lo = delta.max(2), delta.min(2)
    penalty = np.log(cv + 1e-6)
    d = np.where(
        cv[None, :] == 0,
        np.where(hi <= 0, lo, hi),
        np.maximum(np.maximum(hi, -lo), penalty - penalty[:, None]),
    )
    np.fill_diagonal(d, np.inf)
    return d


def zones(x, d, w):
    score = d.min(1)
    ids = np.flatnonzero(score >= 0)
    if len(ids) <= len(w):
        return np.argsort(-score, kind="stable")[: len(w)]
    labels = angles(x, w).argmin(1)
    while len(ids) > len(w):
        group = np.bincount(labels[ids]).argmax()
        local = np.flatnonzero(labels[ids] == group)
        worst = d[np.ix_(ids[local], ids)].min(1).argmin()
        ids = np.delete(ids, local[worst])
    return ids


def select(pool, w, ideal, feasible_ideal):
    n = len(w)
    pop = Population(pool)
    g = np.maximum(pop.get_constraints(), 0)
    cv = (g / np.maximum(1, g.max(0))).sum(1)
    f = pop.get_costs()
    x = f - ideal + 1e-6
    d = indicator(x, cv)
    ids = np.flatnonzero(cv == 0)
    if len(ids) > n:
        ids = ids[region(f[ids] - feasible_ideal + 1e-6, d[np.ix_(ids, ids)], n)]
    else:
        ids = cv.argsort(kind="stable")[:n]
    return Population([pool[j] for j in zones(x, d, w)]), Population([pool[j] for j in ids])


class ICMA(GeneticOptimizer):
    """Constraint indicator selection with a second population for feasible search."""

    min_population = 3

    def post_initialization_hook(self):
        self.constrained = self.pop
        self.w = simplex_design(self.problem.n_objs, self.pop_size)
        self.ideal = self.pop.get_costs().min(0)
        self.feasible_ideal = np.full_like(self.ideal, np.inf)
        self.alternative = PolynomialMutator(
            self.problem.lb,
            self.problem.ub,
            mutation_rate=0.5 / self.problem.n_dims,
            eta=0.75,
            seed=int(self.generator.integers(2**32)),
        )

    def differential_trials(self, epoch):
        n, rng = self.pop_size, self.generator
        k = int(n * (1 - (epoch - 1) / self.epoch))
        parents = Population(
            [
                p.agents[i]
                for p, count in [(self.pop, k), (self.constrained, n - k)]
                for i in rng.choice(n, count, replace=False)
            ]
        )
        x = parents.get_solutions()
        near = neighbors(parents.get_costs(), self.ideal)
        a, b = np.array([rng.choice(row, 2, replace=False) for row in near]).T
        b = np.where(rng.random(n) > 0.7, rng.integers(n, size=n), b)
        cr, mutate = (1, self.mutator) if rng.random() < 0.5 else (0.5, self.alternative)
        return self.make_agents(mutate.batch(x + 0.5 * (x[a] - x[b]) * (rng.random(x.shape) < cr)))

    def evolve(self, epoch):
        new = self.differential_trials(epoch)
        pool = self.pop.agents + new + self.constrained.agents
        f = Population(pool).get_costs()
        self.ideal = np.minimum(self.ideal, f.min(0))
        feasible = f[Population(pool).get_cv() == 0]
        if len(feasible):
            self.feasible_ideal = np.minimum(self.feasible_ideal, feasible.min(0))
        self.pop, self.constrained = select(pool, self.w, self.ideal, self.feasible_ideal)
        self.archive = self.find_extreme_points(self.constrained.agents)

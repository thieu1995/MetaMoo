"""Decision variable analyses for large-scale optimization (Ma et al.)."""

import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist

from metamoo.algorithms.lmea import distribute
from metamoo.algorithms.nsga1 import GeneticOptimizer
from metamoo.core.mutator import PolynomialMutator
from metamoo.core.prototype import Population
from metamoo.core.repairer import BoundRepair
from metamoo.utils.kriging import latin_design
from metamoo.utils.pareto import dominates, front_indices


class MOEADVA(GeneticOptimizer):
    """Identify monotone dominance chains and their interacting components."""

    def __init__(self, epoch, pop_size, *, probes=20, checks=6, **kwargs):
        super().__init__(epoch, pop_size, **kwargs)
        if (
            not isinstance(probes, int)
            or probes < 2
            or not isinstance(checks, int)
            or checks < 1
            or pop_size < 3
        ):
            raise ValueError("Use probes>=2, checks>=1 and pop_size>=3")
        self.probes, self.checks = probes, checks

    def initialization(self):
        rng, n = self.generator, self.pop_size
        lb, ub = self.problem.lb, self.problem.ub
        if self._default_repair:
            self.repairer = BoundRepair(lb, ub)
        d = len(lb)
        chain = np.zeros(d, bool)
        for j in range(d):
            x = np.tile(rng.uniform(lb, ub), (self.probes, 1))
            t = (np.arange(self.probes) + rng.random(self.probes)) / self.probes
            x[:, j] = lb[j] + t * (ub[j] - lb[j])
            chain[j] = len(front_indices(Population(self.make_agents(x)).get_costs())) == self.probes
        self.diverse = np.flatnonzero(~chain)
        x = rng.uniform(lb, ub, (n, d))
        if len(self.diverse) == 1:
            j = self.diverse[0]
            x[:, j] = np.linspace(lb[j], ub[j], n)
        elif 1 < len(self.diverse) <= 4:
            x[:, self.diverse] = latin_design(n, lb, ub, rng)[:, self.diverse]
        self.pop = Population(self.make_agents(x))
        graph = np.zeros((d, d), bool)
        for i in range(d):
            for j in range(i):
                for _ in range(self.checks):
                    k = rng.integers(n)
                    a = self.pop.agents[k]
                    y = np.tile(a.solution, (3, 1))
                    y[[0, 2], i] = rng.uniform(lb[i], ub[i])
                    y[[1, 2], j] = rng.uniform(lb[j], ub[j])
                    u, v, both = self.make_agents(y)
                    graph[i, j] |= np.any((u.costs - a.costs) * (both.costs - v.costs) < 0)
                    for trial, eligible in [(u, chain[i]), (v, chain[j]), (both, chain[i] and chain[j])]:
                        if eligible and dominates(trial, self.pop.agents[k]):
                            self.pop.agents[k] = trial
        ids = np.flatnonzero(chain)
        count, labels = connected_components(graph[np.ix_(ids, ids)], directed=False)
        self.groups = [ids[labels == i] for i in range(count)]
        dist = cdist(x[:, ~chain], x[:, ~chain])
        np.fill_diagonal(dist, np.inf)
        self.near = dist.argsort(axis=1)[:, : max(2, (n + 9) // 10)]

    def evolve(self, epoch):
        n, rng = self.pop_size, self.generator
        if not self.groups:
            self.pop = distribute(self.pop.agents + self.children(*self.pairs(n)), n, rng)
        for g in self.groups:
            mutate = PolynomialMutator(
                self.problem.lb[g],
                self.problem.ub[g],
                mutation_rate=0.5 / len(g),
                seed=int(rng.integers(2**32)),
            )
            for i, a in enumerate(self.pop.agents):
                j, k = rng.choice(self.near[i] if rng.random() < 0.9 else n, 2, replace=False)
                y = a.solution.copy()
                y[g] += 0.5 * (self.pop.agents[j].solution[g] - self.pop.agents[k].solution[g])
                y[g] = mutate.batch(y[None, g])[0]
                trial = self.make_agent(y)
                if trial.costs.sum() < a.costs.sum():
                    self.pop.agents[i] = trial

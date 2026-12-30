"""Cooperative coevolutionary GDE3 (Antonio and Coello Coello)."""

import numpy as np

from metamoo.algorithms.gde3 import GDE3
from metamoo.core.mutator import PolynomialMutator
from metamoo.core.prototype import Population
from metamoo.core.repairer import BoundRepair
from metamoo.core.selector import Nsga2Selector
from metamoo.utils.pareto import rank_agents


class CCGDE3(GDE3):
    """Two independently evolving blocks represented by complete observations."""

    def combine(self):
        pool = self.groups[0].agents + self.groups[1].agents
        selector = Nsga2Selector()
        selector.generator = self.generator
        self.pop = Population(selector.do(pool, rank_agents(pool, self.pop_size), self.pop_size))

    def initialization(self):
        p = self.problem
        if p.n_dims < 2:
            raise ValueError("CCGDE3 requires at least two coordinates")
        if self._default_repair:
            self.repairer = BoundRepair(p.lb, p.ub)
        self.blocks = np.array_split(self.generator.permutation(p.n_dims), 2)
        n = int(np.ceil(0.8 * self.pop_size))
        x = self.generator.uniform(p.lb, p.ub, (n, p.n_dims))
        self.groups = []
        for block in self.blocks:
            y = x[self.generator.integers(n, size=n)]
            y[:, block] = x[:, block]
            self.groups.append(Population(self.make_agents(y)))
        self.combine()

    def evolve(self, epoch):
        contexts = [Population(self.find_extreme_points(g.agents)).get_solutions() for g in self.groups]
        for i, block in enumerate(self.blocks):
            group = self.groups[i]
            x = group.get_solutions()[:, block]
            n = len(x)
            a, b = self.generator.integers(n, size=(2, n))
            mutant = x + np.where(self.generator.random(x.shape) < self.cr, self.scale * (x[a] - x[b]), 0)
            op = PolynomialMutator(self.problem.lb[block], self.problem.ub[block])
            op.generator = self.generator
            context = contexts[1 - i]
            y = context[self.generator.integers(len(context), size=n)]
            y[:, block] = op.batch(mutant)
            pool = [c for a, b in zip(group.agents, self.make_agents(y)) for c in self.compete(a, b)]
            self.groups[i] = Population(self.selector.do(pool, self.non_dominated_sorting(pool)[0], n))
        self.combine()

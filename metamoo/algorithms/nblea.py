"""Nested bilevel evolutionary algorithm (Sinha, Malo and Deb)."""

import numpy as np
from scipy.spatial.distance import cdist

from metamoo.algorithms._cooperation import tournaments
from metamoo.core.mutator import PolynomialMutator
from metamoo.core.optimizer import Optimizer
from metamoo.core.prototype import Population
from metamoo.core.repairer import BoundRepair


class NBLEA(Optimizer):
    """Minimize one scalar per level using separate decisions and residuals."""

    def __init__(self, epoch, pop_size, *, upper_dims, upper_constraints=0, lower_steps=20, **kwargs):
        super().__init__(**kwargs)
        if (
            not all(isinstance(k, int) and k >= 0 for k in (upper_dims, upper_constraints, lower_steps))
            or upper_dims == 0
        ):
            raise ValueError("Supply a positive upper dimension and nonnegative counts")
        self.epoch, self.pop_size = epoch, pop_size
        self.split, self.cut, self.lower_steps = upper_dims, upper_constraints, lower_steps

    def initialization(self):
        p = self.problem
        if self.split >= p.n_dims:
            raise ValueError("Reserve at least one follower coordinate")
        if self._default_repair:
            self.repairer = BoundRepair(p.lb, p.ub)
        self.upper, self.lower = slice(0, self.split), slice(self.split, None)
        self.mutators = [
            PolynomialMutator(p.lb[s], p.ub[s], seed=int(self.generator.integers(2**32)))
            for s in (self.upper, self.lower)
        ]
        self.upper_evaluations = self.lower_evaluations = 0
        self.pop = Population(self.initialize_leaders())

    def initialize_leaders(self):
        p = self.problem
        x = self.generator.uniform(p.lb[self.upper], p.ub[self.upper], (self.pop_size, self.split))
        return [self.respond(u, None) for u in x]

    def evaluate(self, x, level):
        agents = self.make_agents(x)
        if level:
            self.lower_evaluations += len(agents)
        else:
            self.upper_evaluations += len(agents)
        if self.problem.n_objs != 2 or self.cut > Population(agents).get_constraints().shape[1]:
            raise ValueError("Expected two objectives and a valid upper constraint count")
        return agents

    def order(self, pool, level):
        pop = Population(pool)
        cols = slice(self.cut, None) if level else slice(0, self.cut)
        cv = np.maximum(0, pop.get_constraints()[:, cols]).sum(1)
        return np.lexsort((pop.get_costs()[:, level], cv))

    def propose(self, pool, level):
        ids = tournaments(self.generator, self.order(pool, level).argsort(), 3)
        parents = Population([pool[i] for i in ids]).get_solutions()
        x = parents[:, self.lower if level else self.upper]
        offset = x - x.mean(0)
        diff = np.roll(x, 1, axis=0) - np.roll(x, -1, axis=0)
        y = x + 0.1 * offset + 0.5 * np.abs(offset).mean(1, keepdims=True) * diff
        copy = self.generator.random(3) > 0.9
        y[copy] = x[copy]
        return parents, self.mutators[level].batch(y)

    def replace(self, pool, new, level):
        ids = self.generator.choice(len(pool), 2, replace=False)
        contest = [pool[i] for i in ids] + new
        for j, k in zip(ids, self.order(contest, level)):
            pool[j] = contest[k]

    def search(self, u, seeds):
        p = self.problem
        x = self.generator.uniform(p.lb, p.ub, (self.pop_size, p.n_dims))
        x[:, self.upper] = u
        if seeds is not None:
            seeds = np.atleast_2d(seeds)[: self.pop_size]
            x[: len(seeds), self.lower] = seeds
        pool = self.evaluate(x, 1)
        for _ in range(self.lower_steps):
            parents, y = self.propose(pool, 1)
            parents[:, self.lower] = y
            self.replace(pool, self.evaluate(parents, 1), 1)
        return pool[self.order(pool, 1)[0]]

    def respond(self, u, seed):
        follower = self.search(u, seed)
        return self.evaluate([follower.solution], 0)[0]

    def evolve(self, epoch):
        pool = self.pop.agents
        parents, trial = self.propose(pool, 0)
        near = cdist(trial, parents[:, self.upper]).argmin(1)
        new = [self.respond(u, parents[j, self.lower]) for u, j in zip(trial, near)]
        self.replace(pool, new, 0)
        self.leader = pool[self.order(pool, 0)[0]]
        self.archive = [self.leader]

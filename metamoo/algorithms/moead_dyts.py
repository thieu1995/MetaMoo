"""Dynamic Thompson sampling for MOEA/D (Sun and Li, 2020)."""

import numpy as np

from metamoo.algorithms.moead_frrmab import OperatorMOEAD
from metamoo.core.prototype import Agent


def beta_update(parameters, success, cap):
    updated = parameters + np.array([int(success), 1 - int(success)])
    return updated * min(1, cap / updated.sum())


class MOEADDYTS(OperatorMOEAD):
    """Discounted Bernoulli bandit over five operators."""

    def __init__(self, epoch, pop_size, *, cap=100, delta=0.8, **kwargs):
        super().__init__(epoch, pop_size, delta=delta, **kwargs)
        if not 2 <= cap < np.inf:
            raise ValueError("cap must be finite and at least two")
        self.cap = cap

    def post_initialization_hook(self):
        super().post_initialization_hook()
        self.posterior = np.ones((5, 2))
        self.uses = np.zeros(5, int)

    def trial(self, i, indices, op):
        if op < 4:
            return super().trial(i, indices, op)
        x = self.pop.agents[i].solution
        mutant = x + self.generator.random(len(x)) * (self.problem.ub - self.problem.lb)
        return self.make_agent(self.mutator.do(Agent(mutant)).solution)

    def improved(self, child, indices):
        return np.any(self.scalarize(child.costs, indices) < self.scalarize(self.costs[indices], indices))

    def evolve(self, epoch):
        children = []
        for i in self.subproblems(epoch):
            op = self.generator.beta(*self.posterior.T).argmax()
            self.uses[op] += 1
            indices = self.mating_pool(i)
            child = self.trial(i, indices, op)
            self.ideal = np.minimum(self.ideal, child.costs)
            success = self.improved(child, indices)
            self.offer(child, indices)
            self.posterior[op] = beta_update(self.posterior[op], success, self.cap)
            children.append(child)
        self.update_archive(children)

"""Tri-goal evolution, second scheme (Zhou et al.)."""

import numpy as np

from metamoo.algorithms._cooperation import tournaments
from metamoo.algorithms.bige import goals
from metamoo.algorithms.nsga1 import GeneticOptimizer
from metamoo.core.prototype import Population
from metamoo.utils.pareto import front_indices


def violation(g):
    if g.shape[1] == 0:
        return np.zeros(len(g))
    v = np.maximum(g, 0)
    peak = v.max(0)
    return (v / np.where(peak > 0, peak, 1)).mean(1)


def ranks(f):
    result = np.zeros(len(f))
    for i, group in enumerate(front_indices(f)):
        result[group] = i
    return result


class TiGE2(GeneticOptimizer):
    """Combine a bi-goal performance rank with normalized constraint violation."""

    def __init__(self, epoch, pop_size, *, epsilon=0.05, growth=1.01, **kwargs):
        super().__init__(epoch, pop_size, **kwargs)
        if not 0 <= epsilon < np.inf or not 0 < growth < np.inf:
            raise ValueError("Use nonnegative epsilon and positive growth")
        self.epsilon, self.growth = epsilon, growth

    def transform(self, pop):
        cv = violation(pop.get_constraints())
        rank = ranks(goals(pop.get_costs(), self.pop_size, self.generator))
        return np.column_stack((rank + self.penalty * cv, cv))

    def post_initialization_hook(self):
        self.penalty = self.epsilon
        self.values = self.transform(self.pop)
        cv = self.values[:, 1]
        self.fitness = ranks(self.values) + cv / (1 + cv)

    def evolve(self, epoch):
        parents = tournaments(self.generator, self.fitness, 2 * self.pop_size)
        children = Population(self.children(*parents.reshape(2, -1)))
        pool = Population(self.pop.agents + children.agents)
        cv = violation(pool.get_constraints())
        scores = ranks(np.vstack((self.values, self.transform(children)))) + cv / (1 + cv)
        keep = np.argsort(scores, kind="stable")[: self.pop_size]
        self.pop = Population([pool.agents[i] for i in keep])
        self.fitness = scores[keep]
        self.penalty = min(1e15, self.penalty * self.growth)
        self.values = self.transform(self.pop)

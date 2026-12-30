"""Decomposition into small multiobjective subproblems (Liu et al.)."""

import numpy as np

from metamoo.core.optimizer import Optimizer
from metamoo.core.prototype import Population
from metamoo.core.selector import Nsga2Selector
from metamoo.utils.pareto import rank_agents
from metamoo.utils.ref_point import simplex_design
from metamoo.utils.selection import unit


def shrinking_step(rng, shape, progress):
    u = np.maximum(rng.random(shape), 1e-12)
    return rng.uniform(-1, 1, shape) * (1 - u ** (-((1 - progress) ** 0.7)))


class MOEADM2M(Optimizer):
    """Allocate a quota to each angular group and evolve it locally."""

    def __init__(self, epoch, pop_size, *, groups=None, global_rate=0.0, ref_dirs=None, **kwargs):
        super().__init__(**kwargs)
        self.epoch, self.pop_size = epoch, pop_size
        if groups is None:
            groups = min(10, max(1, pop_size // 2)) if ref_dirs is None else len(ref_dirs)
        if not isinstance(groups, int) or not 1 <= groups <= pop_size or not 0 <= global_rate <= 1:
            raise ValueError("Invalid group count or global mating probability")
        self.groups, self.global_rate, self.ref_dirs = groups, global_rate, ref_dirs
        self.selector = Nsga2Selector()

    def post_initialization_hook(self):
        self.weights = simplex_design(self.problem.n_objs, self.groups, self.ref_dirs)
        self.blocks = np.array_split(np.arange(self.pop_size), self.groups)
        self.associate(self.pop.agents)

    def associate(self, pool):
        costs = np.array([a.costs for a in pool])
        directions = unit(costs - np.minimum(costs.min(axis=0), 0))
        labels = np.dot(directions, unit(self.weights).T).argmax(axis=1)
        chosen = []
        for k, block in enumerate(self.blocks):
            group = [pool[i] for i in np.flatnonzero(labels == k)]
            size = len(block)
            if len(group) > size:
                group = self.selector.do(group, rank_agents(group, size), size)
            elif len(group) < size:
                group.extend(pool[j] for j in self.generator.integers(len(pool), size=size - len(group)))
            chosen.extend(a.copy() for a in group)
        self.pop = Population(chosen)

    def mates(self):
        other = np.concatenate([self.generator.choice(b, len(b)) for b in self.blocks])
        change = self.generator.random(self.pop_size) < self.global_rate
        other[change] = self.generator.integers(self.pop_size, size=change.sum())
        return other

    def evolve(self, epoch):
        x = self.pop.get_solutions()
        progress = (epoch - 1) / self.epoch
        lo, hi = self.problem.lb, self.problem.ub
        step = shrinking_step(self.generator, (len(x), 1), progress)
        child = x + step * (x - x[self.mates()])
        mask = self.generator.random(x.shape) < 1 / x.shape[1]
        child += mask * 0.25 * shrinking_step(self.generator, x.shape, progress) * (hi - lo)
        ratio = 0.5 * self.generator.random(x.shape)
        child = np.where(
            child < lo, lo + ratio * (x - lo), np.where(child > hi, hi - ratio * (hi - x), child)
        )
        self.associate(self.pop.agents + self.make_agents(child))

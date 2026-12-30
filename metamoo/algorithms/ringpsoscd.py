"""Ring-topology swarm for multimodal multiobjective problems."""

import numpy as np

from metamoo.core.optimizer import Optimizer
from metamoo.core.prototype import Population


def gaps(values, decision):
    score = np.zeros(len(values))
    for column in values.T:
        order = np.argsort(column, kind="stable")
        span = np.ptp(column)
        if not span:
            continue
        gap = np.diff(column[order]) / span
        score[order[1:-1]] += gap[1:] + gap[:-1]
        if decision:
            score[order[[0, -1]]] += 2 * gap[[0, -1]]
        else:
            score[order[0]] += 1
    return score


def special_crowding(pop):
    x = gaps(pop.get_solutions(), True)
    f = gaps(pop.get_costs(), False)
    return np.where((x > x.mean()) | (f > f.mean()), np.maximum(x, f), np.minimum(x, f))


class RingPSOSCD(Optimizer):
    def __init__(self, epoch, pop_size, *, memory=5, seed=None, **kwargs):
        super().__init__(seed=seed, **kwargs)
        if not isinstance(memory, int) or memory < 1:
            raise ValueError("memory must be a positive integer")
        self.epoch, self.pop_size, self.memory = epoch, pop_size, memory

    def ranked(self, pool, n):
        distinct = {tuple(a.solution): a for a in pool}
        front = self.find_extreme_points(list(distinct.values()))
        order = np.argsort(-special_crowding(Population(front)), kind="stable")
        return [front[i] for i in order[:n]]

    def neighborhoods(self):
        p = self.personal
        n = len(p)
        return [self.ranked(p[i - 1] + p[i] + p[(i + 1) % n], 3 * self.memory) for i in range(n)]

    def post_initialization_hook(self):
        self.limit = (self.problem.ub - self.problem.lb) / 2
        self.velocities = self.generator.uniform(-self.limit, self.limit, self.pop.get_solutions().shape)
        self.personal = [[a] for a in self.pop.agents]
        self.local = self.neighborhoods()

    def evolve(self, epoch):
        x = self.pop.get_solutions()
        p = np.array([a[0].solution for a in self.personal])
        g = np.array([a[0].solution for a in self.local])
        r, s = self.generator.random((2, *x.shape))
        v = 0.7298 * self.velocities + 2.05 * (r * (p - x) + s * (g - x))
        self.velocities = np.clip(v, -self.limit, self.limit)
        y = x + self.velocities
        lo, hi = self.problem.lb, self.problem.ub
        offset = 0.5 * self.limit * self.generator.random(x.shape)
        y = np.where(y < lo, lo + offset, np.where(y > hi, hi - offset, y))
        children = self.make_agents(y)
        self.pop = Population(children)
        self.personal = [self.ranked(group + [a], self.memory) for group, a in zip(self.personal, children)]
        self.local = self.neighborhoods()
        self.archive = self.ranked([a for group in self.local for a in group], self.pop_size)

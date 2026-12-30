"""Enhanced competitive swarm for sparse large-scale problems."""

import numpy as np

from metamoo.algorithms.cmopso import CompetitiveSwarm
from metamoo.core.prototype import Population
from metamoo.utils.pareto import rank_agents


def shrink(x, threshold):
    return np.sign(x) * np.maximum(np.abs(x) - threshold, 0)


def ranks(pool):
    result = np.empty(len(pool), int)
    for i, group in enumerate(rank_agents(pool)):
        result[group] = i
    return result


class SECSO(CompetitiveSwarm):
    min_population = 3

    def __init__(self, *args, high=0.35, low=0.0, **kwargs):
        super().__init__(*args, **kwargs)
        if not 0 <= low <= high < np.inf:
            raise ValueError("Expected 0 <= low <= high")
        self.high, self.low = high, low

    def post_initialization_hook(self):
        self.span = self.problem.ub - self.problem.lb
        self.velocities = self.generator.uniform(
            self.problem.lb, self.problem.ub, self.pop.get_solutions().shape
        )
        self.elite = []

    def global_guide(self):
        front = self.find_extreme_points(self.elite + self.pop.agents)
        distinct = list({tuple(a.solution): a for a in front}.values())
        x = Population(distinct).get_solutions()
        j = self.generator.integers(x.shape[1], size=len(x))
        x[np.arange(len(x)), j] += self.generator.normal(size=len(x)) * self.span[j]
        candidates = distinct + self.make_agents(x)
        self.elite = [candidates[i] for i in self.survival(candidates)]
        weights = self.generator.random(self.problem.n_objs)
        return min(self.elite, key=lambda a: a.costs @ weights).solution

    def compete(self, g):
        x = self.pop.get_solutions()
        v = self.velocities
        local = np.empty_like(x)
        groups = []
        for group in np.array_split(np.arange(len(x)), 3):
            front = self.find_extreme_points([self.pop.agents[j] for j in group])
            local[group] = front[self.generator.integers(len(front))].solution
            groups.append(self.generator.permutation(group))
        rank = ranks(self.pop.agents)
        for triple in zip(*groups):
            ids = np.array(triple)
            k = rank[ids].argmin()
            a, b = self.generator.permutation(np.delete(ids, k))
            r, s, t, u = self.generator.random(4)
            v[a] = r * v[a] + s * (x[ids[k]] - x[a])
            v[b] = 0.7968 * v[b] + 1.4962 * (t * (local[b] - x[b]) + u * (g - x[b]))
            x[[a, b]] += v[[a, b]]
        return Population(self.make_agents(x))

    def evolve(self, epoch):
        amount = self.high + (self.low - self.high) * (epoch - 1) / max(1, self.epoch - 1)
        candidates = self.make_agents(shrink(self.pop.get_solutions(), amount * self.span))
        old, new = np.split(ranks(self.pop.agents + candidates), 2)
        for j in np.flatnonzero(new <= old):
            self.pop.agents[j] = candidates[j]
        self.pop = self.compete(self.global_guide())
        self.archive = None
        self.update_archive(self.elite + self.pop.agents)

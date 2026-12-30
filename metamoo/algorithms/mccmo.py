"""Merge cooperating constraint populations as their searches stabilize."""

import numpy as np

from metamoo.algorithms._cooperation import CooperativeOptimizer, strength_selection, tournaments
from metamoo.core.prototype import Population
from metamoo.utils.pareto import front_indices


def stable(previous, current):
    f = current.get_costs()
    return abs(f.sum() - previous.get_costs().sum()) <= 0.01 * abs(f.mean()) * 10.0 ** (f.shape[1] - 2)


class MCCMO(CooperativeOptimizer):
    """Adaptive cooperation between an unconstrained task and groups of constraints."""

    def fresh(self):
        pop = self.problem.generate_population(self.pop_size)
        self.nfe_counter += self.pop_size
        return pop

    def select(self, pool, ids=None):
        g = Population(pool).get_constraints()
        if ids is not None:
            g = g[:, list(ids)]
        return strength_selection(pool, self.pop_size, np.maximum(g, 0).sum(1))

    def post_initialization_hook(self):
        self.free, self.free_fit = strength_selection(self.pop.agents, self.pop_size)
        self.groups = {}
        self.active = set()
        self.streak = 0
        pool = self.free.agents.copy()
        for j in range(self.pop.get_constraints().shape[1]):
            agents = self.fresh().agents
            pool += agents
            self.groups[j,] = strength_selection(agents, self.pop_size)
        self.pop, self.fit = self.select(pool)

    def combine(self, ready):
        pool = [a for p, _ in self.groups.values() for a in p.agents] + self.pop.agents
        rank = np.empty(len(pool), int)
        for j, row in enumerate(front_indices(Population(pool).get_costs())):
            rank[row] = j
        ranks = rank.reshape(-1, self.pop_size)
        threshold = [ranks[i].min() for i, key in enumerate(self.groups) if key in ready]
        if self.streak >= 2:
            threshold.append(ranks[-1].min())
        if threshold:
            ready.update(key for i, key in enumerate(self.groups) if ranks[i].max() < max(threshold))
        merge = []
        for key in self.groups:
            if key in ready:
                group = self.groups[key][0]
                if (group.get_constraints()[:, list(key)] <= 0).all(1).any():
                    merge.append(key)
                else:
                    self.groups[key] = self.select(self.fresh().agents, key)
        if len(merge) > 1:
            combined = tuple(sorted(j for key in merge for j in key))
            for key in merge:
                del self.groups[key]
                self.active.discard(key)
            self.groups[combined] = self.select(pool, combined)
            self.active.add(combined)

    def evolve(self, epoch):
        n = self.pop_size
        new = self.breed(self.pop, self.fit, n)
        if self.streak < 2:
            new += self.breed(self.free, self.free_fit, n // 2)
        elif (self.free.get_cv() == 0).any():
            a = tournaments(self.generator, self.fit, n // 2)
            b = tournaments(self.generator, self.free_fit, n // 2)
            new += [self.offspring([self.pop.agents[i], self.free.agents[j]]) for i, j in zip(a, b)]
        if len(self.groups) > 1:
            for key, (p, s) in self.groups.items():
                if key in self.active:
                    new += self.breed(p, s, n // 2)
        self.pop, self.fit = self.select(self.pop.agents + new)
        previous = self.free
        self.free, self.free_fit = strength_selection(self.free.agents + new, n)
        self.streak = self.streak + 1 if stable(previous, self.free) else 0
        if len(self.groups) > 1:
            ready = set()
            for key, (p, _) in self.groups.items():
                self.groups[key] = self.select(p.agents + new, key)
                current = self.groups[key][0]
                if stable(p, current):
                    if key not in self.active:
                        self.active.add(key)
                    elif len(front_indices(current.get_costs(), 1)[0]) == n:
                        ready.add(key)
            self.combine(ready)
        if len(self.groups) == 1:
            self.pop, self.fit = self.select(self.pop.agents + next(iter(self.groups.values()))[0].agents)

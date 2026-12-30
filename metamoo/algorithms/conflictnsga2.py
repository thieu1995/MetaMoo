"""NSGA-II with conflict-based objective partitioning."""

import numpy as np

from metamoo.algorithms._ranked import RankedGA, scores_from_fronts
from metamoo.core.prototype import Population
from metamoo.utils.pareto import constrained_fronts, rank_agents
from metamoo.utils.selection import unit


def partition(f, k):
    z = unit((f - f.mean(axis=0)).T)
    conflict = 1 - np.dot(z, z.T)
    np.fill_diagonal(conflict, 0.0)
    remain = list(range(len(z)))
    groups = []
    for part in np.array_split(remain, k):
        pairwise = conflict[np.ix_(remain, remain)]
        ids = [remain.pop(pairwise.max(axis=1).argmax())]
        while len(ids) < len(part):
            distances = conflict[np.ix_(remain, ids)].min(axis=1)
            ids.append(remain.pop(distances.argmax()))
        groups.append(ids)
    return groups


class ConflictNSGA2(RankedGA):
    def __init__(self, *args, groups=2, cycles=10, **kwargs):
        super().__init__(*args, **kwargs)
        if any(not isinstance(i, int) or i < 1 for i in (groups, cycles)):
            raise ValueError("groups and cycles must be positive integers")
        self.groups, self.cycles = groups, cycles

    def post_initialization_hook(self):
        if self.groups > min(self.pop_size, self.problem.n_objs):
            raise ValueError("Too many groups")
        self.period = max(2, int(np.ceil(self.epoch / self.cycles)))
        self.subsets = [np.arange(self.problem.n_objs)]
        self.select(self.pop.agents, 0)

    def select(self, pool, epoch):
        f = Population(pool).get_costs()
        cv = Population(pool).get_cv()
        phase = epoch % self.period
        if phase == 0:
            self.subsets = [np.arange(f.shape[1])]
        elif len(self.subsets) == 1 and phase >= 0.3 * self.period:
            self.subsets = partition(f[rank_agents(pool, 1)[0]], self.groups)
        self.blocks = np.array_split(np.arange(self.pop_size), len(self.subsets))
        chosen = []
        self.ranks = np.empty(self.pop_size, int)
        self.scores = np.empty(self.pop_size)
        for cols, block in zip(self.subsets, self.blocks):
            x = f[:, cols]
            r, s = scores_from_fronts(x, constrained_fronts(x, cv))
            keep = np.lexsort((-s, r))[: len(block)]
            chosen.extend(pool[i] for i in keep)
            self.ranks[block], self.scores[block] = r[keep], s[keep]
        self.pop = Population(chosen)

    def mating(self):
        parents = []
        for block in self.blocks:
            a, b = self.generator.choice(block, (2, 2, len(block)))
            good = (self.ranks[a] < self.ranks[b]) | (
                (self.ranks[a] == self.ranks[b]) & (self.scores[a] >= self.scores[b])
            )
            parents.append(np.where(good, a, b))
        return np.hstack(parents)

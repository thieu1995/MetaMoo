"""Multipopulation search over sparse activity masks (Tian et al.)."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import expit

from metamoo.algorithms._cooperation import tournaments
from metamoo.algorithms._ranked import scores_from_fronts
from metamoo.algorithms.sparseea import SparseEA
from metamoo.core.prototype import Population
from metamoo.utils.pareto import constrained_fronts, rank_agents


@dataclass
class Group:
    agents: list
    guide: np.ndarray

    def representative(self):
        return min(self.agents, key=lambda a: a.costs.mean()).active


def estimate(mask):
    k = int(np.ceil(len(mask) / 10))
    neighbors = cdist(mask, mask, metric="hamming").argsort(axis=1)[:, :k]
    counts = np.bincount(neighbors.ravel(), minlength=len(mask))
    return (mask.mean(0) + counts @ mask / neighbors.size) / 2


def overlap(x, y):
    k = min(x.sum(), y.sum())
    return (x & y).sum() / k if k else float(np.array_equal(x, y))


class MPMMEA(SparseEA):
    """Maintain multiple sparse modes with independent guide vectors."""

    min_population = 4

    def __init__(self, epoch, pop_size, *, interval=50, **kwargs):
        super().__init__(epoch, pop_size, **kwargs)
        if not isinstance(interval, int) or interval < 1:
            raise ValueError("interval must be positive")
        self.interval = interval

    def create(self, x, mask):
        agents = self.make_agents(x * mask)
        for a, row, bits in zip(agents, x, mask):
            a.latent = row
            a.active = bits
        return agents

    def fresh(self, n, counts):
        x = self.sample(n)
        masks = np.zeros_like(x, bool)
        for row in masks:
            row[tournaments(self.generator, counts, self.generator.integers(1, len(counts) + 1))] = True
            counts += row
        return self.create(x, masks)

    def initialization(self):
        self.setup_sparse()
        pool = self.fresh(self.pop_size, np.ones(self.problem.n_dims))
        self.generator.shuffle(pool)
        self.groups = [Group(pool[i::2], np.zeros(self.problem.n_dims)) for i in range(2)]
        for g in self.groups:
            self.select_group(g, len(g.agents))
        self.combine()

    def combine(self):
        agents = [a for g in self.groups for a in g.agents]
        self.pop = Population(agents)
        self.mask = np.array([a.active for a in agents])
        self.values = np.array([a.latent for a in agents])

    def select_group(self, g, n, used=None):
        p = Population(g.agents)
        f = p.get_costs()
        if used is not None:
            f = np.column_stack((f, [(a.active & used).sum() for a in g.agents]))
        ranks, crowd = scores_from_fronts(f, constrained_fronts(f, p.get_cv()))
        _, first = np.unique(f, axis=0, return_index=True)
        repeat = np.ones(len(f), bool)
        repeat[first] = False
        ids = np.lexsort((-crowd, ranks, repeat))[:n]
        g.agents = [g.agents[i] for i in ids]
        g.mating = np.lexsort((-crowd[ids], ranks[ids])).argsort()
        mask = np.array([a.active for a, i in zip(g.agents, ids) if ranks[i] == ranks[ids].min()])
        update = estimate(mask)
        g.guide = 0.9 * g.guide + 0.1 * update if g.guide.any() else update

    def spawn(self, g):
        x = np.array([a.latent for a in g.agents])
        m = np.array([a.active for a in g.agents])
        a, b = tournaments(self.generator, g.mating, 2 * len(x)).reshape(2, -1)
        values, _ = self.vary(x[a], x[b])
        masks = np.where(m[a] == m[b], m[a], self.generator.random(m.shape) < expit(g.guide))
        self.fitness = -g.guide
        for row in masks:
            self.flip(row, np.ones_like(row))
        return self.create(values, masks)

    def ranks(self):
        agents = [a for g in self.groups for a in g.agents]
        rank = np.empty(len(agents))
        for i, front in enumerate(rank_agents(agents)):
            rank[front] = i
        return np.split(rank, np.cumsum([len(g.agents) for g in self.groups[:-1]]))

    def restructure(self):
        groups = self.groups
        reps = [g.representative() for g in groups]
        sim, i, j = max(
            ((overlap(reps[a], reps[b]), a, b) for a, b in combinations(range(len(groups)), 2)),
            default=(0, 0, 0),
        )
        if sim > 0.5:
            groups[i].agents += groups.pop(j).agents
        elif len(groups) < self.pop_size // 2 and all(r.min() == 0 for r in self.ranks()):
            groups.append(Group([], np.zeros(self.problem.n_dims)))
        else:
            return
        total = sum(g.guide for g in groups)
        for i, g in enumerate(groups):
            n = self.pop_size // len(groups) + int(i < self.pop_size % len(groups))
            if len(g.agents) < n:
                g.agents += self.fresh(n - len(g.agents), total.copy())
            self.select_group(g, n)

    def evolve(self, epoch):
        used = None
        for i in np.argsort([r.mean() for r in self.ranks()]):
            g = self.groups[i]
            n = len(g.agents)
            g.agents += self.spawn(g)
            self.select_group(g, n, used)
            used = g.representative().copy() if used is None else used | g.representative()
        if epoch % self.interval == 0:
            self.restructure()
        self.combine()

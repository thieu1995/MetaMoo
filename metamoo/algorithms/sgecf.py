"""Sparsity-guided elitism coevolution (Wu et al.)."""

import numpy as np

from metamoo.algorithms._cooperation import strength_selection, tournaments
from metamoo.algorithms.cpsmoea import ordered
from metamoo.algorithms.sparseea import SparseEA
from metamoo.core.prototype import Population
from metamoo.utils.clustering import kmeans
from metamoo.utils.pareto import rank_agents


class SGECF(SparseEA):
    def select(self, pool, epoch):
        self.pop, _ = strength_selection(pool, self.pop_size, Population(pool).get_cv())

    def initialization(self):
        self.setup_sparse()
        self.single = {}
        n, d = self.pop_size, self.problem.n_dims
        self.fitness = np.zeros(d)
        probes = []
        for _ in range(self.probes or (1 if self.binary.all() else 4)):
            probes.extend(self.probe())
        order = self.fitness.argsort(kind="stable").argsort()
        mask = order[None, :] <= np.arange(d)[:, None]
        values = self.sample(d)
        seeds = self.make_agents(values * mask)
        genes = dict(zip(seeds, zip(values, mask)))
        self.keep(probes + seeds, genes, 0)
        self.single.clear()
        dec = self.sample(n)
        random = np.zeros((n, d), bool)
        for row in random:
            row[tournaments(self.generator, self.fitness, self.generator.integers(1, d + 1))] = True
        initial = self.make_agents(dec * random)
        genes.update(zip(initial, zip(dec, random)))
        self.keep(self.pop.agents + initial, genes, 0)

    def adjust(self, row, side):
        delta = self.target - row.sum()
        if side * delta <= 0:
            row ^= self.generator.random(len(row)) < 1 / len(row)
            return
        for _ in range(int(abs(delta))):
            ids = np.flatnonzero(row != (side > 0))
            j = tournaments(self.generator, side * self.fitness[ids], 1)[0]
            row[ids[j]] = side > 0

    def evolve(self, epoch):
        winners = np.asarray(rank_agents(self.pop.agents, 1)[0])
        sizes = self.mask.sum(1)
        elite = sizes[winners]
        k = min(len(np.unique(elite)), max(1, len(elite) - 1))
        _, centers = kmeans(elite[:, None], k, self.generator)
        self.target = np.median(centers)
        other = np.setdiff1d(np.arange(self.pop_size), winners)
        sparse = sizes[other] <= self.target
        mapping = {a: i for i, a in enumerate(self.pop.agents)}

        def draw(ids, n):
            ranked = ordered([self.pop.agents[i] for i in ids])
            return [mapping[ranked[j]] for j in tournaments(self.generator, np.arange(len(ids)), n)]

        genes = dict(zip(self.pop.agents, zip(self.values, self.mask)))
        pool = list(self.pop.agents)
        for ids, side in ((winners, 0), (other[sparse], 1), (other[~sparse], -1)):
            if not len(ids):
                continue
            a, b = draw(winners, len(ids)), draw(ids, len(ids))
            dec, _ = self.vary(self.values[a], self.values[b])
            mask = np.where(self.generator.random(dec.shape) < 0.5, self.mask[a], self.mask[b])
            for row in mask:
                self.adjust(row, side)
            children = self.make_agents(mask * dec)
            pool.extend(children)
            genes.update(zip(children, zip(dec, mask)))
        self.keep(pool, genes, epoch)

"""Fast clustering for sparse large-scale multiobjective optimization (Tian et al.)."""

import numpy as np

from metamoo.algorithms.sparseea import SparseEA
from metamoo.core.crossover import SBXCrossover
from metamoo.core.mutator import PolynomialMutator
from metamoo.utils.pareto import front_indices


def cluster(mask, groups, rng):
    rate = mask.mean(0)
    gap = abs(rate - 0.5)
    ref = mask[:, [rng.choice(np.flatnonzero(gap == gap.min()))]]
    distance = (mask ^ ref).sum(0) / np.maximum(1, (mask | ref).sum(0))
    labels = np.zeros(len(rate), int)
    ids = np.flatnonzero((rate > 0) & (rate < 1))
    order = ids[distance[ids].argsort(kind="stable")]
    labels[order] = np.arange(len(order)) // max(1, len(ids) // groups)
    labels[rate == 0] = -1
    labels[rate == 1] = -2
    return np.unique(labels, return_inverse=True)[1].ravel()


def compress(x, labels):
    ids = labels.argsort(kind="stable")
    counts = np.bincount(labels)
    sums = np.add.reduceat(x[:, ids], np.r_[0, counts.cumsum()[:-1]], axis=1)
    return sums / counts


class SLMEA(SparseEA):
    """Compete clustered variation against full-space sparse variation."""

    def __init__(self, epoch, pop_size, *, start=20, groups=10, **kwargs):
        super().__init__(epoch, pop_size, **kwargs)
        if not all(isinstance(i, int) and i > 0 for i in (start, groups)):
            raise ValueError("Use positive start and groups")
        self.start, self.initial_groups = start, groups

    def initialization(self):
        self.setup_sparse()
        self.single = {}
        self.probability, self.success, self.groups = 0.5, 0.0, self.initial_groups
        x = self.sample(self.pop_size)
        mask = self.generator.random(x.shape) < self.generator.random((len(x), 1))
        batch = self.make_agents(x * mask)
        self.keep(batch, dict(zip(batch, zip(x, mask))), 0)
        self.records = {}
        self.record()

    def record(self):
        for i in np.flatnonzero(self.ranks == 0):
            self.records[tuple(self.pop.agents[i].costs)] = self.mask[i].copy()
        f = np.array(list(self.records))
        ids = front_indices(f, 1)[0]
        if len(ids) > 100:
            ids = self.generator.choice(ids, 100, replace=False)
        self.records = {tuple(f[i]): self.records[tuple(f[i])] for i in ids}

    def cross_masks(self, a, b):
        n, d = a.shape
        cut = self.generator.integers(1, d + 1, size=(n, 1))
        return np.where(np.arange(d) < cut, a, b) ^ (self.generator.random((n, d)) < 1 / d)

    def evolve(self, epoch):
        a, b = self.mating()
        rng = self.generator
        n = self.pop_size
        selected = (rng.random(n) < self.probability) & (epoch >= self.start)
        x = self.mutator.batch(self.crossover.batch(self.values[a], self.values[b]))
        mask = self.cross_masks(self.mask[a], self.mask[b])
        if selected.any():
            labels = cluster(np.array(list(self.records.values())), self.groups, rng)
            pairs = np.r_[a[selected], b[selected]]
            rate = compress(self.mask[pairs], labels)
            encoded = rate > rng.random(rate.shape)
            mask[selected] = self.cross_masks(*np.split(encoded, 2))[:, labels]
            width = self.problem.ub - self.problem.lb
            z = compress((self.values[pairs] - self.problem.lb) / np.where(width > 0, width, 1), labels)
            lo, hi = np.zeros(z.shape[1]), np.ones(z.shape[1])
            cross = SBXCrossover(lo, hi, seed=int(rng.integers(2**32)))
            mut = PolynomialMutator(lo, hi, seed=int(rng.integers(2**32)))
            x[selected] = self.problem.lb + width * mut.batch(cross.batch(*np.split(z, 2)))[:, labels]
        x[:, self.binary] = 1
        new = self.make_agents(x * mask)
        if selected.any() and not selected.all():
            elite = np.zeros(n, bool)
            elite[front_indices(np.array([a.costs for a in new]), 1)[0]] = True
            u, v = elite[selected].mean(), elite[~selected].mean()
            self.probability = np.clip(0.5 * (self.probability + u / (u + v)), 0.05, 0.95)
            self.groups = min(
                200, x.shape[1], int(np.ceil(self.groups * np.exp((u - self.success) / self.groups)))
            )
            self.success = u
        genes = dict(zip(self.pop.agents, zip(self.values, self.mask)))
        genes.update(zip(new, zip(x, mask)))
        self.keep(self.pop.agents + new, genes, epoch)
        self.record()

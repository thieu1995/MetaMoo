"""Pattern mining for sparse multiobjective optimization (Tian et al.)."""

import numpy as np
from scipy.spatial.distance import cdist

from metamoo.algorithms._cooperation import tournaments
from metamoo.algorithms._surrogate import unseen
from metamoo.algorithms.sparseea import SparseEA
from metamoo.algorithms.spea2 import SPEA2
from metamoo.core.prototype import Population
from metamoo.utils.pareto import constrained_fronts, front_indices


def pattern_cost(patterns, mask, upper):
    """Loss of coverage and average overlap among covered rows."""
    length = mask.sum(1)
    out = np.ones((len(patterns), 2))
    for i, p in enumerate(patterns):
        hit = (~mask | p).all(1) if upper else (~p | mask).all(1)
        if hit.any():
            overlap = np.minimum(p.sum(), length[hit])
            union = np.maximum(p.sum(), length[hit])
            out[i] = 1 - hit.mean(), 1 - np.where(union > 0, overlap / np.maximum(union, 1), 1).mean()
    return out


def balanced(bits, allowed, rate, rng):
    n = allowed.sum(axis=1, keepdims=True)
    ones = (bits & allowed).sum(axis=1, keepdims=True)
    changes = np.minimum(rate * n / 2, np.minimum(ones, n - ones))
    prob = changes / np.maximum(np.where(bits, ones, n - ones), 1)
    return bits ^ (allowed & (rng.random(bits.shape) < prob))


def truncate(values, fronts, n):
    keep = [i for row in fronts[:-1] for i in row]
    last = np.array(fronts[-1])
    if len(last) > n - len(keep):
        d = cdist(values[last], values[last])
        np.fill_diagonal(d, np.inf)
        last = last[SPEA2.survivors(np.zeros(len(last)), d, n - len(keep))]
    ids = np.r_[np.array(keep, int), last]
    ranks = np.repeat(np.arange(len(fronts)), [len(row) for row in fronts])
    return ids, ranks[: len(ids)]


class PMMOEA(SparseEA):
    """Evolve maximal and minimal frequent support patterns."""

    def __init__(self, epoch, pop_size, *, patterns=20, mining_steps=10, **kwargs):
        super().__init__(epoch, pop_size, **kwargs)
        if not all(isinstance(i, int) and i > 0 for i in (patterns, mining_steps)):
            raise ValueError("patterns and mining_steps must be positive")
        self.patterns, self.mining_steps = patterns, mining_steps

    def retain(self, agents, values, masks):
        pool = Population(agents)
        f = pool.get_costs()
        ids, self.ranks = truncate(f, constrained_fronts(f, pool.get_cv(), self.pop_size), self.pop_size)
        self.pop = Population([agents[i] for i in ids])
        self.values, self.mask = values[ids], masks[ids]

    def initialization(self):
        self.setup_sparse()
        x = self.sample(self.pop_size)
        masks = np.zeros_like(x, bool)
        for row in masks:
            row[self.generator.permutation(len(row))[: 1 + int(self.generator.random() ** 2 * len(row))]] = (
                True
            )
        self.retain(self.make_agents(x * masks), x, masks)
        self.upper = self.lower = np.zeros((1, x.shape[1]), bool)

    def mine(self, mask, old, upper):
        rng = self.generator
        count = self.patterns
        cols = np.flatnonzero(mask.any(0))
        if not len(cols):
            return np.zeros((1, mask.shape[1]), bool)
        active = mask[:, cols]
        seeds = []
        for _ in range(count):
            group = active[rng.permutation(len(mask))[: 1 + int(rng.random() ** 2 * len(mask))]]
            seeds.append(group.any(0) if upper else group.all(0))
        ids = rng.choice(len(cols), min(len(cols), max(256, count)), replace=False)
        one = np.arange(len(cols)) == ids[:, None]
        pool = np.vstack((seeds, old[:, cols], active, ~one if upper else one))
        for step in range(self.mining_steps + 1):
            pool = np.unique(pool, axis=0)
            f = pattern_cost(pool, active, upper)
            keep, ranks = truncate(pool, front_indices(f, count), count)
            pool = pool[keep]
            if step < self.mining_steps:
                a, b = tournaments(rng, ranks, 2 * count).reshape(2, -1)
                child = balanced(pool[a], pool[a] != pool[b], 0.5, rng)
                child = balanced(child, np.ones_like(child), 1 / len(cols), rng)
                pool = np.vstack((pool, child))
        result = np.zeros((len(pool), mask.shape[1]), bool)
        result[:, cols] = pool
        return result

    def evolve(self, epoch):
        mask = self.pop.get_solutions()[self.ranks == 0] != 0
        self.upper = self.mine(mask, self.upper, True)
        self.lower = self.mine(mask, self.lower, False)
        i, j = np.where((~self.lower[:, None, :] | self.upper).all(2))
        n = self.pop_size // 2
        a, b = tournaments(self.generator, self.ranks, 2 * n).reshape(2, -1)
        x, _ = self.vary(self.values[a], self.values[b])
        free = np.ones_like(x, bool)
        required = np.zeros_like(free)
        if len(i):
            t = self.generator.integers(len(i), size=n)
            required = self.lower[i[t]]
            free = self.upper[j[t]] & ~required
        child = required | (
            free & balanced(self.mask[a], free & (self.mask[a] != self.mask[b]), 0.5, self.generator)
        )
        child = balanced(child, np.ones_like(child), 1 / x.shape[1], self.generator)
        keep = unseen(x * child, self.pop.get_solutions())
        if len(keep):
            new = self.make_agents(x[keep] * child[keep])
            self.retain(
                self.pop.agents + new, np.vstack((self.values, x[keep])), np.vstack((self.mask, child[keep]))
            )

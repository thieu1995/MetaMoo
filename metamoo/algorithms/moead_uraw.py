"""MOEA/D with uniformly randomly adaptive weights."""

import math

import numpy as np
from scipy.spatial.distance import cdist

from metamoo.algorithms.moead import MOEAD
from metamoo.algorithms.moead_awa import fill_gaps, reciprocal_weights, sparse_front, sparse_subset
from metamoo.algorithms.moead_de import MOEADDE
from metamoo.core.prototype import Population


def random_design(n, m, rng, candidates):
    design = list(np.eye(m)[:n])
    if n > m:
        design.append(np.full(m, 1 / m))
    if len(design) < n:
        pool = rng.random((max(n - len(design), candidates), m))
        pool /= pool.sum(axis=1, keepdims=True)
        nearest = cdist(pool, design).min(axis=1)
        while len(design) < n:
            j = nearest.argmax()
            design.append(pool[j])
            nearest = np.minimum(nearest, np.linalg.norm(pool - pool[j], axis=1))
            nearest[j] = -1
    return np.array(design)


class MOEADURAW(MOEADDE):
    """Random initial design, full sweeps and adaptive sparse redistribution."""

    batch_variation = True

    def __init__(self, epoch, pop_size, *, variation="de", candidates=5000, rate=0.05, **kwargs):
        super().__init__(epoch, pop_size, **kwargs)
        if (
            variation not in ("ga", "de")
            or not isinstance(candidates, int)
            or candidates < 1
            or not 0 < rate < 1
        ):
            raise ValueError("Invalid URAW settings")
        if self.aggregation != "tchebycheff":
            raise ValueError("URAW uses Tchebycheff")
        self.variation, self.candidates, self.rate = variation, candidates, rate
        self.period = max(1, int(0.05 * epoch + 0.5))

    def initial_weights(self):
        if self.ref_dirs is not None:
            return reciprocal_weights(super().initial_weights())
        return reciprocal_weights(
            random_design(self.pop_size, self.problem.n_objs, self.generator, self.candidates)
        )

    def post_initialization_hook(self):
        super().post_initialization_hook()
        self.external = []
        self.adjustments = 0
        self.k = max(2, self.problem.n_objs - 1)

    def propose(self, i, indices):
        if self.variation == "ga":
            return MOEAD.propose(self, i, indices)
        return super().propose(i, indices)

    def redistribute(self, offset=0.0):
        count = min(math.ceil(self.rate * self.pop_size), len(self.external), self.pop_size - 1)
        keep = sparse_subset(self.costs, self.pop_size - count, self.k)
        values = np.array([a.costs for a in self.external])
        add = fill_gaps(self.costs[keep], values, count, self.k)
        self.pop = Population([self.pop.agents[j] for j in keep] + [self.external[j].copy() for j in add])
        self.set_weights(
            np.vstack((self.weights[keep], reciprocal_weights(values[add] - self.ideal + offset)))
        )
        self.costs = self.pop.get_costs()
        self.adjustments += 1

    def sweep(self):
        children = []
        for i in range(self.pop_size):
            pool = self.mating_pool(i)
            child = self.propose(i, pool)
            self.offer(child, pool)
            children.append(child)
        self.update_archive(children)
        return children

    def evolve(self, epoch):
        children = self.sweep()
        if epoch < 0.9 * self.epoch:
            self.external = sparse_front(self.external + children, 2 * self.pop_size, self.k)
            if epoch % self.period == 0:
                self.redistribute()

"""Reference vector regeneration for irregular Pareto fronts."""

import numpy as np

from metamoo.algorithms.rvea import RVEA
from metamoo.algorithms.spea2 import SPEA2
from metamoo.core.prototype import Population
from metamoo.utils.pareto import rank_agents
from metamoo.utils.selection import unit
from metamoo.utils.vectors import adapt_vectors


def regenerate(values, vectors, rng):
    translated = values - values.min(axis=0)
    labels = np.dot(translated, unit(vectors).T).argmax(axis=1)
    vacant = np.bincount(labels, minlength=len(vectors)) == 0
    updated = vectors.copy()
    random = rng.random((vacant.sum(), values.shape[1]))
    updated[vacant] = unit(adapt_vectors(random, values))
    return updated


class RVEAa(RVEA):
    """RVEA* with a second, exploratory set of reference vectors."""

    def post_initialization_hook(self):
        super().post_initialization_hook()
        extra = unit(self.generator.random(self.original.shape))
        self.vectors = np.vstack((self.vectors, extra))

    def adapt(self):
        self.vectors[: self.pop_size] = adapt_vectors(self.original, self.pop.get_costs())

    def select(self, pool, epoch):
        front = rank_agents(pool.agents, limit=1)[0]
        elite = Population([pool.agents[i] for i in front])
        return super().select(elite, epoch)

    def evolve(self, epoch):
        super().evolve(epoch)
        n = self.pop_size
        values = self.pop.get_costs()
        self.vectors[n:] = regenerate(values, self.vectors[n:], self.generator)
        if epoch == self.epoch and len(values) > n:
            rays = unit(values)
            distance = np.maximum(0, 1 - np.dot(rays, rays.T))
            np.fill_diagonal(distance, np.inf)
            keep = SPEA2.survivors(np.zeros(len(values)), distance, n)
            self.pop = Population([self.pop.agents[j] for j in keep])

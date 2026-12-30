"""Bi-criterion evolution (Li, Yang and Liu, 2016)."""

import numpy as np
from scipy.spatial.distance import cdist

from metamoo.algorithms.ibea import IBEA
from metamoo.core.prototype import Population
from metamoo.utils.selection import normalize


def niche_distances(values):
    distances = cdist(values, values)
    np.fill_diagonal(distances, np.inf)
    if len(values) < 2:
        return distances, 0.0
    k = min(3, len(values) - 1) - 1
    return distances, np.partition(distances, k, axis=1)[:, k].mean()


class ParetoExploration:
    """Pareto side of a bi-criterion evolutionary optimizer."""

    def maintain(self, agents):
        front = self.find_extreme_points(agents)
        self.generator.shuffle(front)
        self.nondominated_count = len(front)
        if len(front) > self.pop_size:
            d, r = niche_distances(normalize(Population(front).get_costs()))
            ratios = np.minimum(d / max(r, np.finfo(float).eps), 1)
            keep = np.arange(len(front))
            while len(keep) > self.pop_size:
                sparsity = ratios[np.ix_(keep, keep)].prod(axis=1)
                keep = np.delete(keep, sparsity.argmin())
            front = [front[i] for i in keep]
        self.archive = front

    def explore(self):
        pc = Population(self.archive).get_costs()
        span = np.ptp(pc, axis=0)
        points = normalize(pc)
        other = (self.pop.get_costs() - pc.min(axis=0)) / np.where(span > 0, span, 1)
        _, spacing = niche_distances(points)
        radius = spacing * self.nondominated_count / self.pop_size
        sparse = np.flatnonzero((cdist(points, other) <= radius).sum(axis=1) <= 1)
        mates = self.generator.integers(len(pc), size=len(sparse))
        return [self.offspring([self.archive[i], self.archive[j]]) for i, j in zip(sparse, mates)]


class BCEIBEA(ParetoExploration, IBEA):
    """Exchange offspring between the Pareto archive and an indicator population."""

    def post_initialization_hook(self):
        self.maintain(self.pop.agents)

    def evolve(self, epoch):
        extra = self.explore()
        if extra:
            self.pop = Population(self.select(self.pop.agents + extra))
        children = self.children(*self.mating())
        self.pop = Population(self.select(self.pop.agents + children))
        self.maintain(self.archive + children + extra)

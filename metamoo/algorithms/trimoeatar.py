"""Two archives and recombination for multimodal optimization (Liu et al.)."""

import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist

from metamoo.algorithms._cooperation import tournaments
from metamoo.algorithms.lmea import LMEA
from metamoo.core.prototype import Population
from metamoo.utils.pareto import front_indices, rank_agents
from metamoo.utils.ref_point import simplex_design
from metamoo.utils.selection import angles


def niches(x, score, radius):
    distance = cdist(x, x, "chebyshev") if x.shape[1] else np.zeros((len(x), len(x)))
    rank = np.full(len(x), -1)
    layer = 0
    while (rank < 0).any():
        available = rank < 0
        for i in score.argsort(kind="stable"):
            if available[i]:
                rank[i] = layer
                available[distance[i] < radius] = False
        layer += 1
    return rank


class TriMOEATAR(LMEA):
    """Pair independent convergence peaks with solutions from each direction."""

    def __init__(
        self,
        epoch,
        pop_size,
        *,
        share=0.5,
        radius=0.1,
        peak=0.01,
        directions=100,
        probes=20,
        checks=6,
        **kwargs,
    ):
        super().__init__(epoch, pop_size, probes=probes, checks=checks, **kwargs)
        if not 0 <= share <= 1 or radius <= 0 or peak <= 0:
            raise ValueError("Invalid share, radius or peak tolerance")
        self.share, self.radius, self.peak, self.directions = share, radius, peak, directions

    def classify(self):
        p = self.problem
        d = p.n_dims
        chain = np.zeros(d, bool)
        edges = np.eye(d, dtype=bool)
        for j in range(d):
            x = np.tile(self.generator.uniform(p.lb, p.ub), (self.probes, 1))
            t = (np.arange(self.probes) + self.generator.random(self.probes)) / self.probes
            x[:, j] = p.lb[j] + t * (p.ub[j] - p.lb[j])
            f = np.unique(Population(self.make_agents(x)).get_costs(), axis=0)
            chain[j] = len(front_indices(f)) == len(f)
            for i in range(j):
                edges[i, j] = self.interacts(i, j)
        _, labels = connected_components(edges, directed=False)
        return ~np.isin(labels, labels[~chain])

    def post_initialization_hook(self):
        self.independent = self.classify()
        self.ideal = self.pop.get_costs().min(0)
        self.w = simplex_design(self.problem.n_objs, self.directions)
        self.ca, self.da = [], []
        self.refresh(self.pop.agents)

    def coordinates(self, pool):
        width = self.problem.ub - self.problem.lb
        return (Population(pool).get_solutions() - self.problem.lb) / np.where(width > 0, width, 1)

    def refresh(self, new):
        n = self.pop_size
        pool = new + self.ca
        score = (Population(pool).get_costs() - self.ideal).mean(1)
        rank = niches(self.coordinates(pool)[:, self.independent], score, self.radius)
        keep = rank.argsort(kind="stable")[:n]
        self.ca = [pool[i] for i in keep]
        self.crank, self.score = rank[keep], score[keep]
        pool = new + self.da
        fronts = rank_agents(pool, n)
        keep = [i for row in fronts[:-1] for i in row]
        last = [pool[i] for i in fronts[-1]]
        x = self.coordinates(last)[:, ~self.independent]
        angle = angles(Population(last).get_costs() - self.ideal, self.w)
        labels, score = angle.argmin(1), angle.min(1)
        primary = np.zeros(len(x), bool)
        for j in np.unique(labels):
            row = np.flatnonzero(labels == j)
            primary[row] = niches(x[row], score[row], self.radius) == 0
        count = np.zeros(self.directions, int)
        available = np.ones(len(x), bool)
        for _ in range(n - len(keep)):
            i = np.lexsort((score, count[labels], ~primary, ~available))[0]
            keep.append(fronts[-1][i])
            count[labels[i]] += 1
            available[i] = False
        self.da = [pool[i] for i in keep]
        self.drank = np.repeat(np.arange(len(fronts)), list(map(len, fronts)))[:n]
        self.pop = Population(self.da)

    def evolve(self, epoch):
        k = int(self.pop_size * self.share)
        ids = np.r_[
            tournaments(self.generator, self.crank, k),
            self.pop_size + tournaments(self.generator, self.drank, self.pop_size - k),
        ]
        self.pop = Population(self.ca + self.da)
        ids = self.generator.permutation(ids)
        new = self.children(ids, np.roll(ids, 1))
        self.ideal = np.minimum(self.ideal, Population(new).get_costs().min(0))
        self.refresh(new)
        if epoch == self.epoch and self.independent.any():
            ids = np.flatnonzero((self.crank == 0) & (self.score < self.score.min() + self.peak))
            x = self.pop.get_solutions()
            combined = [np.where(self.independent, self.ca[i].solution, x) for i in ids]
            self.pop = Population(self.make_agents(np.vstack(combined)))

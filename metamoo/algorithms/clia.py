"""Cascade clustering with incremental learning (Ge et al.)."""

import numpy as np
from scipy.spatial.distance import cdist

from metamoo.algorithms._cooperation import tournaments
from metamoo.algorithms.nsga1 import GeneticOptimizer
from metamoo.algorithms.nsls import farthest
from metamoo.core.prototype import Population
from metamoo.utils.margin import margin
from metamoo.utils.pareto import rank_agents
from metamoo.utils.ref_point import simplex_design
from metamoo.utils.selection import angles, normalize, region_rounds


def cascade(pool, rays, n, rng):
    f = normalize(pool.get_costs())
    front = np.asarray(rank_agents(pool.agents, 1)[0])
    theta = angles(f[front], rays)
    active, group = np.unique(theta.argmin(1), return_inverse=True)
    scores = f[front].mean(1) + 5 * np.sin(theta.min(1)) * np.linalg.norm(f[front], axis=1)
    leaders = [np.flatnonzero(group == j)[scores[group == j].argmin()] for j in range(len(active))]
    centers = front[leaders]
    if len(centers) > n:
        return centers[farthest(f[centers], n, rng)], active
    others = np.setdiff1d(np.arange(len(f)), front)
    gap = cdist(f[others], f[centers])
    order = region_rounds(np.r_[group, gap.argmin(1)], np.r_[scores, 1 + scores.max() + gap.min(1)], n)
    return np.r_[front, others][order], active


class CLIA(GeneticOptimizer):
    def __init__(self, *args, patience=5, **kwargs):
        super().__init__(*args, **kwargs)
        if not isinstance(patience, int) or patience < 1:
            raise ValueError("patience must be a positive integer")
        self.patience = patience

    def post_initialization_hook(self):
        self.rays = simplex_design(self.problem.n_objs, self.pop_size)
        self.replay = {}
        self.previous = None
        self.stable = 0

    def learn(self, active):
        self.stable = self.stable + 1 if np.array_equal(self.previous, active) else 1
        self.previous = active
        if self.stable < self.patience or len(active) == len(self.rays):
            return
        n = self.pop_size
        for i, row in enumerate(self.rays):
            self.replay[tuple(row)] = i in active
        self.replay = dict(list(self.replay.items())[-4 * n :])
        predict = margin(np.array(list(self.replay)), list(self.replay.values()))
        candidates = simplex_design(self.problem.n_objs, 4 * n)
        candidates = candidates[cdist(candidates, self.rays[active]).min(1) > 1e-10]
        best = np.argsort(-predict(candidates))[: n - len(active)]
        self.rays = np.vstack((self.rays[active], candidates[best]))
        self.previous = None
        self.stable = 0

    def evolve(self, epoch):
        n = self.pop_size
        parents = tournaments(self.generator, self.pop.get_cv(), 2 * n).reshape(2, n)
        pool = Population(self.pop.agents + self.children(*parents))
        keep, active = cascade(pool, self.rays, n, self.generator)
        self.pop = Population([pool.agents[i] for i in keep])
        self.learn(active)

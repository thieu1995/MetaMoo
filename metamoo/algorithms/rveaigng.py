"""Reference vector adaptation via improved growing neural gas (Liu et al.)."""

import numpy as np

from metamoo.algorithms.ibea import additive_epsilon, indicator_survivors, log_contributions
from metamoo.algorithms.nsga1 import GeneticOptimizer
from metamoo.algorithms.nsls import farthest
from metamoo.core.prototype import Population
from metamoo.utils.gng import GrowingGas
from metamoo.utils.ref_point import simplex_design
from metamoo.utils.selection import angles


def extrapolate(graph):
    result = graph.nodes.copy()
    for i, x in enumerate(graph.nodes):
        near = graph.nodes[graph.age[i] >= 0]
        if len(near) and (np.any(x <= near.min(0)) or np.any(x >= near.max(0))):
            result[i] = np.maximum(0, 2 * x - near.mean(0))
    return result


class RVEAiGNG(GeneticOptimizer):
    """APD selection supported by an evolving graph of reference vectors."""

    def __init__(self, epoch, pop_size, *, alpha=2, interval=50, **kwargs):
        super().__init__(epoch, pop_size, **kwargs)
        if not alpha > 0 or not isinstance(interval, int) or interval < 1:
            raise ValueError("alpha and interval must be positive")
        self.alpha, self.interval = alpha, interval

    def post_initialization_hook(self):
        f = self.pop.get_costs()
        self.ideal = f.min(0)
        self.scale = np.ones(f.shape[1])
        self.vectors = simplex_design(f.shape[1], self.pop_size)
        used = np.unique(angles(f - self.ideal, self.vectors).argmin(1))
        if len(used) < 2:
            used = self.generator.choice(self.pop_size, 2, replace=False)
        self.graph = GrowingGas(self.vectors[used[:2]], self.interval, 50, 0.006, 0.995)
        if len(used) > 2:
            self.graph.train(np.tile(self.vectors[used[2:]], (50, 1)), self.pop_size)
        self.memory = self.find_extreme_points(self.pop.agents)
        self.frozen = False

    def adapt(self, x, epoch):
        rays = x / self.scale
        rays = rays / np.maximum(rays.sum(1, keepdims=True), 1e-12)
        n = self.pop_size
        if len(rays) < 3 or self.frozen:
            return
        if (epoch + 1) % max(1, int(np.ceil(0.1 * (self.epoch + 1)))) == 0:
            span = np.ptp(x, axis=0)
            self.scale = np.where(span > 0, span, 1.0)
        if epoch <= 0.9 * self.epoch:
            if len(self.graph.nodes) >= round(1.5 * n):
                self.graph.filter(self.graph.idle.argsort().argsort() < n)
            self.graph.train(rays, round(1.5 * n))
        self.vectors = extrapolate(self.graph) * self.scale
        if epoch > 0.9 * self.epoch:
            self.frozen = True
            self.vectors = np.unique(np.vstack((self.vectors, rays)), axis=0)

    def evolve(self, epoch):
        n = self.pop_size
        children = self.children(*self.generator.integers(len(self.pop.agents), size=(2, n)))
        self.ideal = np.minimum(self.ideal, Population(children).get_costs().min(0))
        pool = self.find_extreme_points(self.memory + self.pop.agents + children)
        unique = {tuple(a.costs): a for a in pool}
        pool = list(unique.values())
        f = Population(pool).get_costs()
        norm = np.linalg.norm(f - self.ideal, axis=1)
        keep = np.flatnonzero(norm <= 10 * norm.mean())
        if len(keep) > 2 * n:
            keep = keep[indicator_survivors(log_contributions(additive_epsilon(f[keep]), 0.05), 2 * n)]
        self.memory = [pool[i] for i in keep]
        x = f[keep] - self.ideal
        self.adapt(x, epoch)
        gap = angles(self.vectors, self.vectors)
        np.fill_diagonal(gap, np.inf)
        a = angles(x, self.vectors)
        label = a.argmin(1)
        ratio = a.min(1) / np.maximum(gap.min(1)[label], 1e-12)
        apd = (1 + x.shape[1] * (epoch / self.epoch) ** self.alpha * ratio) * norm[keep]
        cv = Population(self.memory).get_cv()
        ids = []
        for j in np.unique(label):
            row = np.flatnonzero(label == j)
            ids.append(row[np.lexsort((apd[row], cv[row]))[0]])
        if len(ids) > n:
            ids = np.asarray(ids)[farthest(x[ids], n, self.generator)]
        self.pop = Population([self.memory[i] for i in ids])

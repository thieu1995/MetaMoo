"""Decomposition with growing neural gas (Liu et al.)."""

import numpy as np
from scipy.spatial.distance import cdist, pdist

from metamoo.algorithms._ranked import RankedGA
from metamoo.core.prototype import Population
from metamoo.utils.gng import GrowingGas
from metamoo.utils.pareto import front_indices, rank_agents
from metamoo.utils.ref_point import simplex_design
from metamoo.utils.selection import angles, normalize, region_rounds, unit


def penalties(nodes, edges, margin):
    theta = np.full(len(nodes), np.inf)
    for i, x in enumerate(nodes):
        delta = x - nodes[edges[i]]
        if len(delta) and np.linalg.norm(delta, axis=1).min() > 0:
            angle = angles(x[None, :], delta).min() - margin
            if angle > 0:
                theta[i] = max(0, 1 / np.tan(angle))
    return theta


class DEAGNG(RankedGA):
    """Learn local PBI penalties on a graph and retain uncovered simplex rays."""

    def __init__(self, epoch, pop_size, *, freeze=0.1, margin=0.314, **kwargs):
        super().__init__(epoch, pop_size, **kwargs)
        if not 0 <= freeze <= 1 or not 0 <= margin < np.pi:
            raise ValueError("Invalid freeze fraction or angular margin")
        self.freeze, self.margin = freeze, margin

    def post_initialization_hook(self):
        f = self.pop.get_costs()
        self.ideal = f.min(0)
        self.data = np.empty((0, f.shape[1]))
        self.base = self.w = simplex_design(f.shape[1], self.pop_size)
        self.theta = np.full(len(self.w), np.inf)
        self.graph = GrowingGas(
            self.generator.random((2, f.shape[1])), round(0.2 * self.pop_size), self.pop_size
        )
        super().post_initialization_hook()

    def adapt(self, observations):
        n = self.pop_size
        data = np.unique(np.vstack((self.data, observations)), axis=0)
        data = data[front_indices(data, 1)[0]]
        d = angles(normalize(data), self.w)
        self.data = data[region_rounds(d.argmin(1), d.min(1), n * data.shape[1])]
        signals = normalize(self.data)
        self.graph.train(self.generator.permutation(signals), min(n, len(signals) // 2), 2 * len(signals))
        nodes = self.graph.rescale(signals)
        projected = nodes / np.maximum(nodes.sum(1, keepdims=True), 1e-12)
        edges = self.graph.age >= 0
        original = self.base
        if len(nodes) > 2 and edges.any():
            gap = min(pdist(original).min(), cdist(projected, projected)[edges].mean())
            original = original[cdist(original, projected).min(1) > gap]
        self.w = np.vstack((original, nodes))
        self.theta = np.r_[np.full(len(original), np.inf), penalties(nodes, edges, self.margin)]

    def select(self, pool, epoch):
        n = self.pop_size
        f = Population(pool).get_costs()
        self.ideal = np.minimum(self.ideal, f.min(0))
        if epoch and epoch <= self.epoch * (1 - self.freeze):
            self.adapt(f[n:])
        fronts = rank_agents(pool, n)
        ids = np.concatenate(fronts)
        total = len(ids) - len(fronts[-1])
        x = (f[ids] - self.ideal) / np.maximum(f[fronts[0]].max(0) - self.ideal, 1e-12)
        projection = np.dot(x, unit(self.w).T)
        gap = np.sqrt(np.maximum(0, (x * x).sum(1, keepdims=True) - projection**2))
        labels = gap.argmin(1)
        score = gap.min(1)
        finite = np.isfinite(self.theta[labels])
        score[finite] = projection[finite, labels[finite]] + self.theta[labels[finite]] * score[finite]
        keep = list(range(total))
        remaining = np.arange(total, len(ids))
        counts = np.bincount(labels[:total], minlength=len(self.w))
        while len(keep) < n:
            occupied = np.unique(labels[remaining])
            j = self.generator.choice(occupied[counts[occupied] == counts[occupied].min()])
            group = remaining[labels[remaining] == j]
            i = self.generator.choice(group) if counts[j] else group[score[group].argmin()]
            counts[j] += 1
            keep.append(i)
            remaining = remaining[remaining != i]
        self.pop = Population([pool[ids[i]] for i in keep])
        self.ranks = np.repeat(np.arange(len(fronts)), list(map(len, fronts)))[:n]
        self.cv, self.scores = self.pop.get_cv(), -counts[labels[keep]]

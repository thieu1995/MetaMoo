"""Clustering-based selection (Denysiuk et al.)."""

import numpy as np
from scipy.cluster.hierarchy import cut_tree, linkage

from metamoo.algorithms.myodemr import MyODEMR
from metamoo.core.prototype import Population
from metamoo.utils.pareto import rank_agents


def representatives(x, count):
    if len(x) <= count:
        return np.arange(len(x))
    direction = x / np.maximum(x.sum(1, keepdims=True), 1e-15)
    labels = cut_tree(linkage(direction, method="average"), n_clusters=count).ravel()
    length = np.linalg.norm(x, axis=1)
    return [np.where(labels == i, length, np.inf).argmin() for i in np.unique(labels)]


class EMyOC(MyODEMR):
    """Choose cluster representatives by distance to the running ideal."""

    def __init__(self, epoch, pop_size, *, cr=0.15, **kwargs):
        super().__init__(epoch, pop_size, cr=cr, targets=1, **kwargs)

    def post_initialization_hook(self):
        self.ideal = self.pop.get_costs().min(0)

    def evolve(self, epoch):
        pool = Population(self.pop.agents + self.trials())
        f = pool.get_costs()
        self.ideal = np.minimum(self.ideal, f.min(0))
        fronts = rank_agents(pool.agents, self.pop_size)
        keep = [pool.agents[i] for row in fronts[:-1] for i in row]
        last = np.asarray(fronts[-1])
        for i in representatives(f[last] - self.ideal, self.pop_size - len(keep)):
            keep.append(pool.agents[last[i]])
        self.pop = Population(keep)

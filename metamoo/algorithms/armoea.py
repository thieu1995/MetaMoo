"""Adaptive references and enhanced IGD (Tian et al., 2018)."""

import numpy as np
from scipy.spatial.distance import cdist

from metamoo.algorithms.nsga1 import GeneticOptimizer
from metamoo.core.prototype import Population
from metamoo.utils.pareto import front_indices, rank_agents
from metamoo.utils.ref_point import simplex_design
from metamoo.utils.selection import unit


def projected_distances(points, directions):
    """Project each ray's closest point onto the ray to set its length."""
    rays = unit(np.maximum(directions, 1e-12))
    depth = np.dot(points, rays.T)
    offset = np.sum(points**2, axis=1)[:, None] - depth**2
    nearest = offset.argmin(axis=0)
    return cdist(points, rays * depth[nearest, np.arange(len(rays)), None])


def removal_delta(distance):
    """Change in unscaled enhanced IGD when each row is omitted."""
    n = len(distance)
    if n < 2:
        return np.zeros(n)
    first, second = distance.argsort(axis=0, kind="stable")[:2]
    columns = np.arange(len(first))
    delta = np.bincount(first, distance[second, columns] - distance[first, columns], minlength=n)
    penalty = distance.min(axis=1)
    penalty[first] = 0
    # A new contributor loses its penalty only once, even if it inherits several rays.
    old, new = np.unique(np.column_stack((first, second)), axis=0).T
    return delta - penalty - np.bincount(old, penalty[new], minlength=n)


def spread(points, seeds, count):
    """Greedy farthest-angle completion of a nonempty set."""
    keep = np.zeros(len(points), bool)
    keep[seeds] = True
    if keep.sum() < min(count, len(points)):
        u = unit(points)
        closest = np.dot(u, u[keep].T).max(axis=1)
        while keep.sum() < min(count, len(points)):
            i = np.where(keep, np.inf, closest).argmin()
            keep[i] = True
            closest = np.maximum(closest, u @ u[i])
    return keep


def enhanced_survivors(pool, size, distances):
    fronts = rank_agents(pool, size)
    keep = [i for group in fronts[:-1] for i in group]
    last = np.asarray(fronts[-1])
    need = size - len(keep)
    if len(last) > need and pool[last[0]].cv == 0:
        points = np.array([pool[i].costs for i in last])
        d = distances(points)
        while len(last) > need:
            drop = removal_delta(d).argmin()
            last = np.delete(last, drop)
            d = np.delete(d, drop, axis=0)
    return Population([pool[i] for i in keep + last[:need].tolist()])


class ARMOEA(GeneticOptimizer):
    """Reference point adaptation driven by enhanced IGD."""

    def post_initialization_hook(self):
        self.weights = simplex_design(self.problem.n_objs, self.pop_size)
        self.samples = np.empty((0, self.problem.n_objs))
        self.ideal = self.nadir = None
        self.adapt(self.pop)

    def adapt(self, pop):
        points = pop.get_costs()[pop.get_cv() == 0]
        archive = np.unique(np.vstack((self.samples, points)), axis=0)
        self.references = self.weights
        self.coverage = 0.0
        if not len(archive):
            return
        self.samples = archive[front_indices(archive, 1)[0]]
        self.ideal = (
            self.samples.min(axis=0)
            if self.ideal is None
            else np.minimum(self.ideal, self.samples.min(axis=0))
        )
        if self.nadir is None:
            self.nadir = self.samples.max(axis=0)
        if len(self.samples) == 1:
            return
        f = self.samples - self.ideal
        span = self.nadir - self.ideal
        rays = self.weights * np.where(span > 1e-12, span, 1)
        d = projected_distances(f, rays)
        winners = np.unique(d.argmin(axis=0))
        valid = rays[np.unique(d[winners].argmin(axis=1))]
        self.coverage = len(valid) / len(rays)
        keep = spread(f, winners, 3 * len(rays))
        self.samples = self.samples[keep]
        pool = np.vstack((valid, f[keep]))
        self.references = pool[spread(pool, np.arange(len(valid)), len(rays))]

    def mating(self):
        cv = self.pop.get_cv()
        feasible = cv == 0
        scores = np.zeros(len(cv))
        if feasible.sum() > 1:
            scores[feasible] = removal_delta(
                projected_distances(self.pop.get_costs()[feasible] - self.ideal, self.references)
            )
        a, b = self.pairs(2 * self.pop_size)
        return np.split(np.where((cv[a] < cv[b]) | ((cv[a] == cv[b]) & (scores[a] >= scores[b])), a, b), 2)

    def select(self, pool):
        self.pop = enhanced_survivors(
            pool, self.pop_size, lambda f: projected_distances(f - self.ideal, self.references)
        )
        if np.all(self.pop.get_cv() == 0):
            self.nadir = self.pop.get_costs().max(axis=0)

    def evolve(self, epoch):
        children = self.children(*self.mating())
        self.adapt(Population(children))
        self.select(self.pop.agents + children)

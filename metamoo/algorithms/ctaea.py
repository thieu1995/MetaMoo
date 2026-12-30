"""Constrained two-archive evolutionary algorithm (Li et al.)."""

import numpy as np
from scipy.spatial.distance import cdist

from metamoo.algorithms.moead import aggregate
from metamoo.algorithms.nsga1 import GeneticOptimizer
from metamoo.core.prototype import Population
from metamoo.utils.pareto import dominates, front_indices
from metamoo.utils.ref_point import simplex_design
from metamoo.utils.selection import normalize, unit


def region_fitness(values, weights):
    scaled = normalize(values)
    labels = np.dot(scaled, unit(weights).T).argmax(axis=1)
    scores = aggregate(values, weights[labels], values.min(axis=0), "inverse")
    return labels, scores


def convergence_indices(values, cv, weights, rng):
    n = len(weights)
    feasible = np.flatnonzero(cv <= 0)
    if len(feasible) == n:
        return feasible
    if len(feasible) < n:
        rest = np.flatnonzero(cv > 0)
        _, g = region_fitness(values[rest], weights)
        fronts = front_indices(np.column_stack((cv[rest], g)), n - len(feasible))
        last = fronts[-1]
        fronts[-1] = np.asarray(last)[np.argsort(cv[rest[last]], kind="stable")]
        return np.r_[feasible, rest[np.concatenate(fronts)[: n - len(feasible)]]]
    fronts = front_indices(values[feasible], n)
    keep = feasible[np.concatenate(fronts)]
    while len(keep) > n:
        labels, g = region_fitness(values[keep], weights)
        counts = np.bincount(labels)
        crowded = rng.choice(np.flatnonzero(counts == counts.max()))
        group = np.flatnonzero(labels == crowded)
        x = values[keep[group]]
        dist = cdist(x, x)
        np.fill_diagonal(dist, np.inf)
        pair = group[dist.min(axis=1) == dist.min()]
        keep = np.delete(keep, pair[g[pair].argmax()])
    return keep


def diversity_indices(ca, values, weights):
    n = len(weights)
    labels, g = region_fitness(np.vstack((ca, values)), weights)
    counts = np.bincount(labels[: len(ca)], minlength=n)
    labels, g = labels[len(ca) :], g[len(ca) :]
    available = np.ones(len(values), bool)
    keep = []
    level = 1
    while len(keep) < n:
        for j in np.flatnonzero(counts < level):
            for _ in range(level - counts[j]):
                group = np.flatnonzero(available & (labels == j))
                if not len(group):
                    break
                first = group[front_indices(values[group], 1)[0]]
                best = first[g[first].argmin()]
                keep.append(best)
                available[best] = False
                if len(keep) == n:
                    return keep
        level += 1


class CTAEA(GeneticOptimizer):
    """Restricted mating between constrained and diversity-oriented archives."""

    def __init__(self, epoch, pop_size, *, ref_dirs=None, **kwargs):
        super().__init__(epoch, pop_size, **kwargs)
        self.ref_dirs = ref_dirs

    def post_initialization_hook(self):
        self.weights = simplex_design(self.problem.n_objs, self.pop_size, self.ref_dirs)
        self.diversity = Population([a.copy() for a in self.pop.agents])

    def tournament(self, pop):
        a, b = [pop.agents[i] for i in self.generator.integers(self.pop_size, size=2)]
        if a.cv > 0 and b.cv > 0:
            return a if self.generator.random() < 0.5 else b
        if dominates(a, b):
            return a
        if dominates(b, a):
            return b
        return a if self.generator.random() < 0.5 else b

    def shares(self):
        combined = np.vstack((self.pop.get_costs(), self.diversity.get_costs()))
        front = np.asarray(front_indices(combined, 1)[0])
        return np.array([(front < self.pop_size).sum(), (front >= self.pop_size).sum()]) / len(combined)

    def evolve(self, epoch):
        pc, pd = self.shares()
        first = self.pop if pc > pd else self.diversity
        children = []
        for _ in range(self.pop_size):
            second = self.pop if self.generator.random() < pc else self.diversity
            children.append(self.offspring([self.tournament(first), self.tournament(second)]))
        pool = Population(self.pop.agents + children)
        keep = convergence_indices(pool.get_costs(), pool.get_cv(), self.weights, self.generator)
        self.pop = Population([pool.agents[i] for i in keep])
        pool = Population(self.diversity.agents + children)
        keep = diversity_indices(self.pop.get_costs(), pool.get_costs(), self.weights)
        self.diversity = Population([pool.agents[i].copy() for i in keep])
